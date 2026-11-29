#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (stdlib only):
  1. Floor/inactive readings: the low cluster separated from the active
     level by the largest log-gap in the lower values, refined against the
     median of the nearest active neighbours in time.
  2. Rules A/B on active readings (glitches included): <15 active readings
     or an active span <14 days -> insufficient_data.
  3. Isolated glitches (deviating strongly from both temporal neighbours)
     are dropped from trend fitting only.
  4. A 7-day-window median-smoothed log series is scanned for a departure
     from the early baseline; episodes are classified by shape (persistent
     flat -> step_stable, persistent rising -> sustained_rise, elevation
     with recovery -> spike_recovery, none -> no_change).
  5. A tail-only departure with 2-5 elevated readings and <7 days from
     its midpoint to the last active reading -> insufficient_data (rule C).
  6. Onset is refined on the raw readings near the departure (forward
     median crossing for steps/spikes, back-extrapolation of the rising
     limb for rises).
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right
from statistics import median

# --- tunables -------------------------------------------------------------
FLOOR_GAP_RATIO = 1.45    # largest low-end ratio gap that marks the floor
FLOOR_LOCAL_RATIO = 0.45  # below this fraction of the local active level
GLITCH_UP = 2.2           # times the neighbour medians (both sides)
GLITCH_DOWN = 0.45
DEP_MIN_LOG = 0.15        # min log departure that counts as a change
DEP_SIGMA_MULT = 3.0      # ... or this many smoothed-noise sigmas
N_BINS = 96               # smoothed-series evaluation points
SMOOTH_HALF_DAYS = 3.5    # half-width of the smoothing window (days)
SPIKE_MIN_DAYS = 3.0      # min elevation span for a genuine spike
SPIKE_MIN_READINGS = 4    # min elevated readings for a genuine spike
CONFIRM_PRE_N = 6         # readings strictly before onset
CONFIRM_PRE_SPAN = 10.0   # ... spanning this many days
CONFIRM_POST_N = 7        # readings at/after onset
CONFIRM_POST_SPAN = 14.0  # ... spanning this many days
RULE_C_MAX_ELEVATED = 5   # rule C: 2..5 elevated tail readings
RULE_C_MAX_DAYS = 7.0     # rule C: <7 days midpoint -> last active
LEVEL_TOL_LOG = 0.12      # "same level" tolerance for operating levels

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def _med(xs):
    return median(xs)


def _mad_sigma(xs):
    """Robust sigma from a list of residuals."""
    if not xs:
        return 0.0
    m = _med(xs)
    return 1.4826 * _med([abs(x - m) for x in xs])


# --- floor / inactive readings -------------------------------------------
def _p75(xs):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.75 * (len(s) - 1)))]


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def detect_floor(t, v):
    """Return a boolean list: True where the reading is an inactive floor.

    Two detectors, either may mark a reading as floor:
    G (global): the values below the largest ratio gap in the lower
       sorted values. A below-gap set that trends strongly upward with
       time is a rise's early values, not floor, and is rescued.
    L (local): a reading far below the active level around it in time.
       The local level is the min of the 75th percentiles of the
       readings in the 10 days before and the 10 days after it (the min
       keeps a step's far side from masquerading as the local level).
       Evaluated on a ~1-day grid for speed.
    """
    n = len(v)
    is_floor = [False] * n
    if n == 0:
        return is_floor
    # --- detector G ------------------------------------------------------
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    # Largest ratio gap between consecutive sorted values, lower 95%.
    # A floor cluster can be most of the readings (rule A), so the
    # boundary may sit high in the sorted order; if no gap clears the
    # bar there, a large gap anywhere still counts.
    cut = -1
    best = 1.0
    lim = max(1, int(0.95 * n))
    for k in range(lim - 1):
        if sv[k] > 0:
            r = sv[k + 1] / sv[k]
            if r > best:
                best = r
                cut = k
    if best <= FLOOR_GAP_RATIO:
        for k in range(n - 1):
            if sv[k] > 0:
                r = sv[k + 1] / sv[k]
                if r > 2.0 and r > best:
                    best = r
                    cut = k
    g_set = []
    if cut >= 0 and best > FLOOR_GAP_RATIO:
        g_set = [order[k] for k in range(cut + 1)]
        # temporal guard: a below-gap set that ENDS before the
        # above-gap set starts is a step/rise's early level, not a
        # floor cluster (floor readings interleave with active ones
        # across the series). Only a very large gap overrides it.
        if best < 5.0 and len(g_set) >= 3:
            g_lookup = set(g_set)
            bt = sorted(t[i] for i in g_set)
            at = sorted(t[i] for i in range(n) if i not in g_lookup)
            if bt and at:
                p90_b = bt[int(0.9 * (len(bt) - 1))]
                p10_a = at[int(0.1 * (len(at) - 1))]
                if p90_b < p10_a:
                    g_set = []
        # rescue: a below-gap set that rises strongly with time AND
        # continues smoothly into the above-gap readings is the early
        # part of a genuine rise, not a floor cluster (a floor cluster
        # may drift upward itself, but the jump to the active level is
        # a discontinuity off its trend line)
        if len(g_set) >= 3:
            gt = [t[i] for i in g_set]
            gv = [math.log(v[i]) if v[i] > 0 else -30.0 for i in g_set]
            rng = max(gv) - min(gv)
            if rng > math.log(2.0) and _pearson(gt, gv) > 0.5:
                g_lookup = set(g_set)
                above_idx = [i for i in range(n) if i not in g_lookup]
                above_idx.sort(key=lambda i: t[i])
                if above_idx:
                    # trend line through the below-gap set
                    mx = sum(gt) / len(gt)
                    my = sum(gv) / len(gv)
                    sxx = sum((x - mx) ** 2 for x in gt)
                    sxy = sum((x - mx) * (y - my)
                              for x, y in zip(gt, gv))
                    slope = sxy / sxx if sxx > 0 else 0.0
                    res = []
                    for i in above_idx[:3]:
                        pred = my + slope * (t[i] - mx)
                        res.append(math.log(v[i]) - pred)
                    if res and _med(res) < 0.8:
                        g_set = []
    for i in g_set:
        is_floor[i] = True
    # --- detector L ------------------------------------------------------
    span = t[-1] - t[0]
    if span <= 0:
        return is_floor
    spacing = max(0.25, min(1.0, span / 96.0))
    n_grid = int(span / spacing) + 1
    grid_t = [t[0] + k * spacing for k in range(n_grid)]
    # local level at each grid point: min(p75 of prev 10d, p75 of next 10d)
    grid_level = []
    for g in grid_t:
        lo = bisect_left(t, g - 10.0)
        hi = bisect_left(t, g)
        prev = v[lo:hi]
        lo2 = bisect_right(t, g)
        hi2 = bisect_right(t, g + 10.0)
        nxt = v[lo2:hi2]
        def _sub(xs):
            if len(xs) > 200:
                step = len(xs) / 200.0
                return [xs[int(j * step)] for j in range(200)]
            return xs
        pp = _p75(_sub(prev))
        pn = _p75(_sub(nxt))
        cands = [x for x in (pp, pn) if x is not None]
        grid_level.append(min(cands) if cands else None)
    for i in range(n):
        if is_floor[i]:
            continue
        k = int(round((t[i] - t[0]) / spacing))
        k = max(0, min(n_grid - 1, k))
        lvl = grid_level[k]
        if lvl is None:
            continue
        if v[i] < FLOOR_LOCAL_RATIO * lvl:
            is_floor[i] = True
    return is_floor


# --- glitches --------------------------------------------------------------
def detect_glitches(t, v, active):
    """Isolated readings far from BOTH temporal neighbour medians.

    active: boolean list. Returns a boolean list (True = glitch).
    Glitches stay 'active' for rules A/B; they are only dropped from
    trend fitting.
    """
    n = len(v)
    is_glitch = [False] * n
    act = [i for i in range(n) if active[i]]
    if len(act) < 3:
        return is_glitch
    pos_of = {idx: p for p, idx in enumerate(act)}
    for p, i in enumerate(act):
        prev_vals = [v[act[q]] for q in range(max(0, p - 5), p)]
        next_vals = [v[act[q]] for q in range(p + 1, min(len(act), p + 6))]
        if not prev_vals and not next_vals:
            continue
        up = down = True
        if prev_vals:
            pm = _med(prev_vals)
            up = up and v[i] > GLITCH_UP * pm
            down = down and v[i] < GLITCH_DOWN * pm
        if next_vals:
            nm = _med(next_vals)
            up = up and v[i] > GLITCH_UP * nm
            down = down and v[i] < GLITCH_DOWN * nm
        is_glitch[i] = bool(up or down)
    return is_glitch


# --- smoothing ---------------------------------------------------------------
def smooth_series(tc, lc):
    """Median-smoothed log series on N_BINS evenly spaced centres.

    Each centre takes the median of clean readings within
    +/-SMOOTH_HALF_DAYS (subsampled to <=800 readings). Returns
    (centres, values) with None for empty bins.
    """
    n = len(tc)
    if n == 0:
        return [], []
    t0, t1 = tc[0], tc[-1]
    span = t1 - t0
    if span <= 0:
        return [t0], [_med(lc)]
    centres = [t0 + (k + 0.5) * span / N_BINS for k in range(N_BINS)]
    vals = []
    for c in centres:
        lo = bisect_left(tc, c - SMOOTH_HALF_DAYS)
        hi = bisect_right(tc, c + SMOOTH_HALF_DAYS)
        w = lc[lo:hi]
        if not w:
            vals.append(None)
            continue
        if len(w) > 800:
            step = len(w) / 800.0
            w = [w[int(j * step)] for j in range(800)]
        vals.append(_med(w))
    return centres, vals


def _fill_none(vals):
    """Linear interpolation over None bins (nearest fill at the ends)."""
    out = list(vals)
    n = len(out)
    known = [i for i, x in enumerate(out) if x is not None]
    if not known:
        return [0.0] * n
    first, last = known[0], known[-1]
    for i in range(first):
        out[i] = out[first]
    for i in range(last + 1, n):
        out[i] = out[last]
    prev = first
    for k in known[1:]:
        if k > prev + 1:
            a, b = out[prev], out[k]
            for i in range(prev + 1, k):
                out[i] = a + (b - a) * (i - prev) / (k - prev)
        prev = k
    return out


# --- onset refinement --------------------------------------------------------
def _forward_median_onset(tc, vc, start_idx, level, persist_days=4.0):
    """First time from start_idx where the median of the clean readings
    within the next 5 days reaches `level` AND the level is still
    exceeded ~4 days later (a brief bump crosses the level but does
    not persist, so it is skipped and scanning continues). The window
    is time-bounded, not a fixed count: with sparse sampling a
    fixed-count median can span weeks and fire far too early.
    Falls back to the first reading >= level."""
    n = len(tc)
    for i in range(start_idx, n):
        # time-bounded window; break early (a scan to the end of the
        # series for every i is quadratic and blows the time cap on
        # dense cases)
        w = []
        for k in range(i, n):
            if tc[k] - tc[i] > 7.0:
                break
            w.append(vc[k])
        if len(w) >= 2 and _med(w) >= level:
            # persistence: readings ~4 days later must still exceed it
            later = []
            for k in range(i + 1, n):
                dt = tc[k] - tc[i]
                if dt > persist_days + 5.0:
                    break
                if dt >= persist_days:
                    later.append(vc[k])
            if len(later) >= 2 and _med(later) < level:
                continue  # transient bump; keep scanning
            return tc[i]
    for i in range(start_idx, n):
        if vc[i] >= level:
            return tc[i]
    return tc[min(start_idx, n - 1)]


def _spike_onset(tc, vc, base, peak_val):
    """Onset of a spike: walk back from the peak reading to the last
    near-baseline readings, then take the midpoint to the first
    elevated reading. The spike's climb is only a few days, so the
    last baseline pair brackets the departure closely."""
    n = len(tc)
    if n < 3 or peak_val <= base:
        return None
    i_peak = max(range(n), key=lambda k: vc[k])
    thresh = base + 0.12 * (peak_val - base)
    i0 = None
    for k in range(i_peak - 1, 0, -1):
        if vc[k] <= thresh and vc[k - 1] <= thresh:
            i0 = k
            break
    if i0 is None:
        for k in range(i_peak - 1, -1, -1):
            if vc[k] <= thresh:
                i0 = k
                break
    if i0 is None or i0 + 1 >= n:
        return tc[i_peak]
    return (tc[i0] + tc[i0 + 1]) / 2.0


def _rise_onset_grid(tc, vc, base, vend, cross_t, region_start=None):
    """Grid-search the departure time of a rise.

    Fits flat-then-curve models (value-linear, value-quadratic,
    value-square-root, log-linear) to the rising region and picks the
    (t0, model) with the smallest robust residual. A convex rise
    defeats back-extrapolation of a straight line, but a quadratic
    fitted to it extrapolates back to the true departure.
    Returns None when the region is too thin to fit.
    """
    delta = vend - base
    if delta <= 0 or len(tc) < 10:
        return None
    # rising region: from the departure (see depart_t below) to the end,
    # excluding the saturated top; the early shape is what pins t0, so
    # the region must reach back before the departure, not just 25 days
    # before the crossing
    r0 = region_start if region_start is not None else cross_t - 25.0
    reg = [(t, x) for t, x in zip(tc, vc)
           if t >= r0 and x < base + 0.95 * delta]
    if len(reg) < 8:
        return None
    if len(reg) > 200:
        step = len(reg) / 200.0
        reg = [reg[int(j * step)] for j in range(200)]
    t_end = reg[-1][0]
    # candidate onsets: reading times in the window before the crossing
    cands = sorted(set(t for t, _ in reg if t <= cross_t))
    if not cands:
        return None
    if len(cands) > 50:
        step = len(cands) / 50.0
        cands = [cands[int(j * step)] for j in range(50)]
    log_base = math.log(base) if base > 0 else 0.0
    log_delta = math.log(vend / base) if base > 0 and vend > base else 0.0
    # best (norm, t0) per model; the linear model wins unless another
    # model fits clearly better (a curved model can always mimic a
    # straight rise from an earlier onset, so parsimony matters)
    per_model = {}
    for t0 in cands:
        for space, p in (("v", 1.0), ("v", 2.0), ("v", 0.5), ("l", 1.0)):
            # fit s on the rising part only
            num = den = 0.0
            for (t, x) in reg:
                if t < t0:
                    continue
                if space == "v":
                    xx = (t - t0) ** p
                    yy = x - base
                else:
                    xx = t - t0
                    yy = math.log(x) - log_base if x > 0 else -log_base
                num += xx * yy
                den += xx * xx
            if den <= 0:
                continue
            s = num / den
            if s <= 0:
                continue
            # robust residual over the whole region
            res = []
            for (t, x) in reg:
                if t < t0:
                    pred = base if space == "v" else log_base
                    yy = x if space == "v" else (math.log(x) if x > 0 else log_base)
                else:
                    if space == "v":
                        pred = base + s * (t - t0) ** p
                        yy = x
                    else:
                        pred = log_base + s * (t - t0)
                        yy = math.log(x) if x > 0 else log_base
                res.append(abs(yy - pred))
            scale = delta if space == "v" else (log_delta or 1.0)
            norm = _med(res) / scale if scale > 0 else 1e9
            key = (space, p)
            if key not in per_model or norm < per_model[key][0]:
                per_model[key] = (norm, t0)
    if ("v", 1.0) not in per_model:
        return None
    base_norm, base_t0 = per_model[("v", 1.0)]
    best_norm, best_t0 = base_norm, base_t0
    for key, (norm, t0) in per_model.items():
        if key != ("v", 1.0) and norm < 0.85 * base_norm and norm < best_norm:
            best_norm, best_t0 = norm, t0
    if best_norm > 0.25:
        return None
    return best_t0


def _rise_onset(tc, vc, base, vend, cross_t):
    """Back-extrapolate the rising limb to the baseline.

    Uses the earliest limb readings (values between base+5% and
    base+50% of the rise) for a least-squares line -- the early limb is
    the least curved part -- and the last near-baseline reading before
    the limb; averages the two estimates.
    """
    delta = vend - base
    if delta <= 0:
        return cross_t
    # robust noise scale of the baseline (first 15% of the series)
    span = tc[-1] - tc[0] if len(tc) > 1 else 0.0
    early_vals = [vc[k] for k in range(len(tc))
                  if tc[k] <= tc[0] + 0.15 * span] if span > 0 else vc[:5]
    if len(early_vals) >= 5:
        e_med = _med(early_vals)
        sig_v = 1.4826 * _med([abs(x - e_med) for x in early_vals])
    else:
        sig_v = 0.0
    lo_v, hi_v = base + 0.05 * delta, base + 0.5 * delta
    limb = [(tc[i], vc[i]) for i in range(len(tc))
            if lo_v <= vc[i] <= hi_v and tc[i] >= cross_t - 20.0]
    line_t = None
    if len(limb) >= 3:
        use = limb[:min(6, len(limb))]
        xs = [p[0] for p in use]
        ys = [p[1] for p in use]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        if sxx > 0:
            slope = sxy / sxx
            if slope > 0:
                line_t = mx + (base - my) / slope
    # last near-baseline reading before the limb starts
    near_t = None
    if limb:
        first_limb_t = limb[0][0]
        thresh = base + max(0.02 * delta, sig_v)
        cands = [i for i in range(len(tc))
                 if tc[i] < first_limb_t and vc[i] <= thresh]
        if cands:
            # require the readings after it to mostly exceed the threshold
            for i in reversed(cands):
                after = vc[i + 1:i + 5]
                if len(after) >= 2 and sum(1 for x in after
                                           if x > thresh) >= len(after) - 1:
                    near_t = tc[i]
                    break
            if near_t is None:
                near_t = tc[cands[-1]]
    ests = [e for e in (line_t, near_t) if e is not None]
    if not ests:
        return cross_t
    est = sum(ests) / len(ests)
    # clamp to a sane window around the departure: the onset precedes
    # the first limb reading, but a slow rise starts well before it
    lo = min(cross_t, limb[0][0] if limb else cross_t) - 15.0 if limb else cross_t
    hi = limb[0][0] if limb else cross_t
    return max(min(est, hi), lo)


# --- main classification -------------------------------------------------------
def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    is_floor = detect_floor(t, v)
    active = [not f for f in is_floor]
    act_idx = [i for i in range(n) if active[i]]
    n_a = len(act_idx)
    # Rule A
    if n_a < 15:
        return "insufficient_data", None
    # Rule B (active glitches kept as timestamps)
    span_a = t[act_idx[-1]] - t[act_idx[0]]
    if span_a < 14.0:
        return "insufficient_data", None

    is_glitch = detect_glitches(t, v, active)
    clean = [i for i in act_idx if not is_glitch[i]]
    if len(clean) < 15:
        clean = act_idx  # degenerate: fall back to all active readings
    tc = [t[i] for i in clean]
    vc = [v[i] for i in clean]
    lc = [math.log(x) if x > 0 else math.log(1e-12) for x in vc]

    centres, svals = smooth_series(tc, lc)
    # Only bins that actually hold readings count: bins inside a data
    # gap carry no information, so they are dropped (a gap is
    # transparent to an episode, never interpolated across it).
    real = [(c, x) for c, x in zip(centres, svals) if x is not None]
    if not real:
        return "no_change", None
    rc = [p[0] for p in real]
    s = [p[1] for p in real]
    span_c = tc[-1] - tc[0]
    # Detection baseline: a low quantile of the real bins in the first
    # 30% of the span. It is deliberately a little low (a start
    # transient or a correlated-noise wander must not hide a change);
    # every candidate is re-validated against E_re, the median of all
    # pre-onset readings, which is the accurate baseline.
    e_seg = [x for c, x in real if c <= tc[0] + 0.30 * span_c]
    if len(e_seg) < 3:
        e_seg = s[:3]
    e_seg_sorted = sorted(e_seg)
    early = e_seg_sorted[max(0, int(0.25 * (len(e_seg_sorted) - 1)))]
    # late baseline: median of the last 10 real bins
    k_end = max(1, min(10, len(s) // 6 or 1))
    late = _med(s[-k_end:])
    # smoothed noise from residuals vs a 3-bin rolling median
    resid = []
    for j in range(len(s)):
        w = s[max(0, j - 1):min(len(s), j + 2)]
        resid.append(s[j] - _med(w))
    sig_s = _mad_sigma(resid)
    dep = max(DEP_MIN_LOG, DEP_SIGMA_MULT * sig_s)

    # episodes: runs where the smoothed series exceeds early + dep
    above = [x > early + dep for x in s]
    episodes = []
    j = 0
    while j < len(s):
        if not above[j]:
            j += 1
            continue
        a = j
        while j < len(s) and (above[j] or s[j] > early + dep / 2.0):
            j += 1
        b = j - 1
        episodes.append((a, b))
        # merge episodes separated by a short dip
    merged = []
    for ep in episodes:
        if merged and rc[ep[0]] - rc[merged[-1][1]] < 3.0:
            merged[-1] = (merged[-1][0], ep[1])
        else:
            merged.append(ep)
    episodes = merged

    t_first_act, t_last_act = t[act_idx[0]], t[act_idx[-1]]

    def pre_stats(t_on):
        pre = [i for i in act_idx if t[i] < t_on]
        if not pre:
            return 0, 0.0
        return len(pre), t[pre[-1]] - t[pre[0]]

    def post_stats(t_on):
        post = [i for i in act_idx if t[i] >= t_on]
        if not post:
            return 0, 0.0
        return len(post), t[post[-1]] - t[post[0]]

    def frac_near_level(idxs, level_log):
        if not idxs:
            return 0.0
        return sum(1 for i in idxs
                   if abs(math.log(v[i]) - level_log) < LEVEL_TOL_LOG) / len(idxs)

    for (a, b) in episodes:
        ep_t0, ep_t1 = rc[a], rc[b]
        peak = max(s[a:b + 1])
        if peak < early + dep:
            continue
        # elevated clean readings in this episode (by time window)
        elev = [i for i in clean
                if ep_t0 - 1.0 <= t[i] <= ep_t1 + 1.0
                and math.log(v[i]) > early + dep / 2.0]

        # --- departure time from the smoothed series -------------------
        # Walk back from the episode's peak bin to the last bin sitting
        # near the baseline: a noise bump before the real change (or a
        # dip inside a data gap) must not drag the search start early.
        # base_t is that last near-baseline bin; the true departure can
        # precede it by the detection lag of a slow rise, so the grid
        # region reaches 15 days further back.
        peak_bin = a + max(range(b - a + 1), key=lambda k: s[a + k])
        depart_bin = peak_bin
        # walk back through the whole smoothed series, not just this
        # episode: the last near-baseline bin may sit before the
        # episode starts (a data gap can hide the departure)
        while depart_bin > 0 and s[depart_bin - 1] > early + dep / 4.0:
            depart_bin -= 1
        base_t = rc[depart_bin - 1] if depart_bin > 0 else rc[0]
        depart_t = base_t - 15.0

        # --- preliminary onset (detection baseline) ----------------------
        # generic mid-level: halfway (in log) between the detection
        # baseline and the episode's peak; works for steps, rises and
        # spikes alike
        start_i = next((k for k in range(len(tc))
                        if tc[k] >= min(ep_t0 - 5.0, base_t)),
                       len(tc) - 1)
        mid_level = math.exp((early + peak) / 2.0)
        onset0 = _forward_median_onset(tc, vc, start_i, mid_level)

        # --- re-estimated baseline from all pre-onset readings ----------
        pre_clean = [k for k in range(len(tc)) if tc[k] < onset0]
        if len(pre_clean) >= 6:
            base_log = _med([lc[k] for k in pre_clean])
        else:
            base_log = early

        # --- recovery: the level after the episode -----------------------
        # (immediate post-episode bins when the episode ends, else the
        # last 20% of the series). A recovery is back near the accurate
        # baseline and clearly below the peak. "Near" is judged against
        # the pre-onset readings' spread too: a post level inside the
        # pre-change level's own upper range is a recovery even if the
        # median baseline drifted a little (e.g. across a long gap).
        if b < len(s) - 1:
            post_seg = [x for c, x in real
                        if rc[b] < c <= rc[b] + 0.20 * span_c]
            if len(post_seg) < 3:
                post_seg = s[b + 1:]
            post_level = _med(post_seg)
        else:
            post_seg = [x for c, x in real
                        if c >= tc[-1] - 0.20 * span_c]
            post_level = _med(post_seg) if len(post_seg) >= 3 else _med(s[-3:])
        pre_p90 = None
        if len(pre_clean) >= 6:
            _s = sorted(lc[k] for k in pre_clean)
            pre_p90 = _s[min(len(_s) - 1, int(0.9 * (len(_s) - 1)))]
        near_base = (post_level < base_log + 0.22
                     or (pre_p90 is not None
                         and post_level < pre_p90 + 0.08))
        is_recovery = near_base and post_level < peak - 0.10
        shape = "spike" if is_recovery else "persistent"

        # --- rule C: tail-only departure, 2..5 elevated, recent --------
        # (checked before shape: a tail departure that is too short to
        # confirm is insufficient data, not a change)
        tail = ep_t1 >= rc[-1] - (rc[-1] - rc[0]) * 0.08
        if tail:
            elev_tail = [k for k in range(len(tc))
                         if tc[k] >= onset0
                         and lc[k] > base_log + 0.15]
            if 2 <= len(elev_tail) <= RULE_C_MAX_ELEVATED:
                pre_act = [i for i in act_idx if t[i] < onset0]
                first_elev_act = [i for i in act_idx
                                  if t[i] >= onset0
                                  and math.log(v[i]) > base_log + 0.15]
                if pre_act and first_elev_act:
                    mid = (t[pre_act[-1]] + t[first_elev_act[0]]) / 2.0
                    if t_last_act - mid < RULE_C_MAX_DAYS:
                        # not a restart transient / return to an earlier
                        # high regime
                        peak_log = max(lc[k] for k in elev_tail)
                        pre_orig = [clean[k] for k in pre_clean]
                        if frac_near_level(pre_orig, peak_log) <= 0.25:
                            return "insufficient_data", None
                        # a return to an earlier high regime: fall through
                        continue

        if shape == "spike":
            # genuine spike peaks well above the re-estimated baseline
            if peak < base_log + 0.25:
                continue
            ep_days = ep_t1 - ep_t0
            if ep_days < SPIKE_MIN_DAYS and len(elev) < SPIKE_MIN_READINGS:
                continue  # too brief: a transient, not a spike
            if len(elev) < 3:
                continue
            # transient check: peak at the very start and then a steady decay
            ep_vals = [v[i] for i in elev]
            peak_i = max(range(len(ep_vals)), key=lambda k: ep_vals[k])
            if peak_i == 0 and len(ep_vals) >= 4:
                dec = all(ep_vals[k + 1] < ep_vals[k] * 0.95
                          for k in range(min(3, len(ep_vals) - 1)))
                if dec:
                    continue  # restart transient
            # return to an earlier high regime?
            pre_orig = [clean[k] for k in pre_clean]
            if frac_near_level(pre_orig, peak) > 0.25:
                continue
            # recovery must hold against the re-estimated baseline too
            if not (near_base and post_level < peak - 0.10):
                continue
            mid_level = math.exp(base_log + 0.3 * (peak - base_log))
            peak_val = max(vc[k] for k in range(len(tc))
                           if ep_t0 - 1.0 <= tc[k] <= ep_t1 + 1.0)
            onset = _spike_onset(tc, vc, math.exp(base_log), peak_val)
            if onset is None:
                onset = _forward_median_onset(tc, vc, start_i, mid_level)
            # a genuine spike departs fast: if the walk-back lands far
            # before the episode started, this is a slow drift, not a
            # spike (the pre-change level had already drifted up)
            if onset < ep_t0 - 15.0:
                continue
            label = "spike_recovery"
        else:
            # persistent: the episode's own peak must clear the
            # re-estimated baseline (this rejects noise bumps that only
            # looked elevated against a low detection baseline)
            if peak < base_log + 0.18:
                continue
            mid_level = math.exp((base_log + late) / 2.0)
            onset = _forward_median_onset(tc, vc, start_i, mid_level)
            # step vs rise: how long does the level take to climb from
            # 10% to 70% of the total change, measured on the CLEAN
            # readings (floor readings are excluded, so a floor stretch
            # after the change cannot stretch the measured transition
            # the way it can in the smoothed series)? A step or a short
            # ramp jumps in a few days; a rise takes weeks. The
            # forward-median crossing is persistence-checked, so a noise
            # bump cannot start the clock early.
            post_idx = [k for k in range(len(tc)) if tc[k] >= onset]
            amp = late - base_log
            if amp > 0:
                lvl_i = next((k for k in range(len(tc))
                              if tc[k] >= base_t - 2.0), len(tc) - 1)
                t10 = _forward_median_onset(
                    tc, vc, lvl_i, math.exp(base_log + 0.10 * amp))
                t70 = _forward_median_onset(
                    tc, vc, lvl_i, math.exp(base_log + 0.70 * amp))
                rising = (t70 - t10) > 10.0
            else:
                rising = False
            label = "sustained_rise" if rising else "step_stable"
            if rising:
                if late < base_log + 0.20:
                    continue  # a rise must end clearly above baseline
                if len(post_idx) >= 2:
                    vend = math.exp(_med([lc[k] for k in post_idx[-max(2, len(post_idx) // 6):]]))
                else:
                    vend = math.exp(late)
                base = math.exp(base_log)
                onset = _rise_onset(tc, vc, base, vend, onset)
                grid_t0 = _rise_onset_grid(tc, vc, base, vend, onset,
                                           region_start=depart_t)
                if grid_t0 is not None:
                    # hedge the two estimators: the grid fits the shape,
                    # the back-extrapolation is steadier on noisy data
                    onset = 0.5 * (onset + grid_t0)

        # confirmation counts around the refined onset
        pre_n, pre_span = pre_stats(onset)
        post_n, post_span = post_stats(onset)
        if pre_n < CONFIRM_PRE_N or pre_span < CONFIRM_PRE_SPAN:
            continue  # too early to confirm; look for a later episode
        if post_n < CONFIRM_POST_N or post_span < CONFIRM_POST_SPAN:
            # ambiguous zone the pack excludes; a clear departure still
            # reads as a change unless it is a rule-C tail (handled above)
            if post_n < 2 or post_span < 3.0:
                continue
        # operating-level check for steps: the new level must not have
        # been present before the change
        if label == "step_stable":
            pre_clean_idx = [i for i in clean if t[i] < onset]
            if frac_near_level(pre_clean_idx, late) > 0.25:
                continue
            post_clean = [i for i in clean if t[i] >= onset]
            half = post_clean[len(post_clean) // 2:]
            if frac_near_level(half, base_log) > 0.25:
                continue
        onset = min(max(onset, t[0]), t[-1])
        return label, round(float(onset), 4)

    # --- rule C tail check: a short tail departure the smoother misses
    # (only 2-5 elevated readings in the last days never lift a 7-day
    # median). A departure this short cannot be confirmed, so it is
    # insufficient data -- unless it decays (a restart transient) or
    # returns to an earlier high regime.
    t_last = tc[-1]
    tail_idx = [k for k in range(len(tc)) if tc[k] >= t_last - 7.0]
    if len(tail_idx) >= 2:
        # local baseline: the two weeks just before the tail window
        pre_tail = [k for k in range(len(tc))
                    if t_last - 21.0 <= tc[k] < t_last - 7.0]
        if len(pre_tail) < 6:
            pre_tail = [k for k in range(len(tc)) if tc[k] < t_last - 7.0]
        if len(pre_tail) >= 6:
            tail_base = _med([lc[k] for k in pre_tail])
            elev_tail = [k for k in tail_idx if lc[k] > tail_base + 0.30]
            if 2 <= len(elev_tail) <= RULE_C_MAX_ELEVATED:
                first_e = _med([vc[k] for k in elev_tail[:2]])
                last_e = _med([vc[k] for k in elev_tail[-2:]])
                peak_log = max(lc[k] for k in elev_tail)
                pre_orig = [clean[k] for k in pre_tail]
                if (last_e >= 0.85 * first_e
                        and frac_near_level(pre_orig, peak_log) <= 0.25):
                    pre_act = [i for i in act_idx if t[i] < tc[elev_tail[0]]]
                    if pre_act:
                        mid = (t[pre_act[-1]] + tc[elev_tail[0]]) / 2.0
                        if t_last_act - mid < RULE_C_MAX_DAYS:
                            return "insufficient_data", None

    return "no_change", None


def solve_case(data):
    t = [float(x) for x in data.get("timestamps", [])]
    v = [float(x) for x in data.get("values", [])]
    if len(t) != len(v) or not t:
        return {"label": "insufficient_data", "onset_time": None}
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    stems = []
    if len(argv) > 1:
        stems = [argv[1]]
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        stems = [nm[:-3] for nm in names if nm.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for stem in stems:
        in_path = os.path.join(in_dir, stem + ".in")
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            ans = solve_case(data)
        except Exception:
            ans = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
