#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads a UTF-8 JSON line from each .in file in MAKEFUN_INPUT_DIR
(default /input) and writes a UTF-8 JSON line with exactly the keys
label and onset_time to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output), using the same stem.

Input keys are timestamps and values, equal-length arrays. Output label
is one of sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data; onset_time is a finite number for a change and null
otherwise. Python 3.13, standard library only. Deterministic.
"""

import bisect
import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


def _log(x):
    return math.log(x)


def _med(xs):
    return float(median(xs))


# ---------------------------------------------------------------- floor split

def floor_split(ts, vs):
    """Split low floor readings from the active baseline.

    Returns the indices (into ts/vs) of the active readings, or None when
    no floor split is accepted (then every reading is active).
    """
    n = len(vs)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: vs[i])
    svals = [vs[i] for i in order]
    best_ratio = 1.0
    best_k = -1
    for k in range(n - 1):
        if svals[k] <= 0:
            continue
        r = svals[k + 1] / svals[k]
        if r > best_ratio:
            best_ratio = r
            best_k = k
    if best_k < 0 or best_ratio <= 1.4:
        return None
    lower_idx = order[: best_k + 1]
    upper_idx = order[best_k + 1:]
    if len(lower_idx) < 2 or len(upper_idx) < 3:
        return None
    med_lo = _med([vs[i] for i in lower_idx])
    med_hi = _med([vs[i] for i in upper_idx])
    if med_lo <= 0 or med_hi <= 0:
        return None
    centre = med_hi / med_lo
    if centre <= 2.5:
        return None
    if best_ratio < 2.5 and len(upper_idx) < 6:
        return None
    t_lo = [ts[i] for i in lower_idx]
    t_hi = [ts[i] for i in upper_idx]
    lo_span = (min(t_lo), max(t_lo))
    hi_span = (min(t_hi), max(t_hi))
    total_span = max(ts) - min(ts)
    if total_span <= 0:
        return None

    def frac_in(points, span):
        if not points:
            return 0.0
        c = 0
        for t in points:
            if span[0] <= t <= span[1]:
                c += 1
        return c / len(points)

    overlap = min(frac_in(t_lo, hi_span), frac_in(t_hi, lo_span))
    if overlap > 0.3:
        return upper_idx
    # floor ramp: lower median far below upper, lower cluster wide in time
    if med_lo / med_hi < 0.2 and (lo_span[1] - lo_span[0]) >= 0.5 * total_span:
        return upper_idx
    # short active window inside a long floor stretch (rule B shape)
    if (hi_span[1] - hi_span[0]) < 0.3 * total_span and (
        lo_span[1] - lo_span[0]
    ) > 0.7 * total_span:
        return upper_idx
    return None


# ------------------------------------------------------------------- glitches

def find_glitches(vals):
    """Flag isolated sensor glitches among time-ordered active values.

    A reading is a glitch when it is > 3.5x or < 1/3.5x the median of its
    +-4 active neighbours and both adjacent readings are < 2x that median.
    """
    n = len(vals)
    bad = [False] * n
    for i in range(n):
        neigh = [
            vals[j]
            for j in range(max(0, i - 4), min(n, i + 5))
            if j != i
        ]
        if len(neigh) < 2:
            continue
        m = _med(neigh)
        if m <= 0:
            continue
        v = vals[i]
        if v > 3.5 * m or v < m / 3.5:
            adj = []
            if i - 1 >= 0:
                adj.append(vals[i - 1])
            if i + 1 < n:
                adj.append(vals[i + 1])
            if all(a < 2.0 * m for a in adj):
                bad[i] = True
    return bad


# ------------------------------------------------------------------ smoothing

def smooth_bins(cts, cvals):
    """Bin clean readings by 1-day median, then a +-3.5-day sliding median.

    Returns (bin_times, bin_values) with bin time = median timestamp of
    the readings in the bin.
    """
    groups = {}
    for t, v in zip(cts, cvals):
        groups.setdefault(int(math.floor(t)), []).append((t, v))
    days = sorted(groups)
    btime = []
    bval = []
    for d in days:
        pts = groups[d]
        btime.append(_med([p[0] for p in pts]))
        bval.append(_med([p[1] for p in pts]))
    n = len(btime)
    out = []
    for i in range(n):
        lo = bisect.bisect_left(btime, btime[i] - 3.5)
        hi = bisect.bisect_right(btime, btime[i] + 3.5)
        out.append(_med(bval[lo:hi]))
    return btime, out


# ---------------------------------------------------------------------- fits

def _linfit(xs, ys):
    """Least-squares line y = a + b*x; returns (a, b) or None."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        sxx += dx * dx
        sxy += dx * (y - my)
    if sxx <= 0:
        return None
    b = sxy / sxx
    return (my - b * mx, b)


def _quadfit(xs, ys):
    """Least-squares quadratic y = a + b*x + c*x^2; returns (a, b, c)."""
    n = len(xs)
    if n < 3:
        return None
    # normal equations, solved by Gaussian elimination
    s0 = float(n)
    s1 = sum(xs)
    s2 = sum(x * x for x in xs)
    s3 = sum(x * x * x for x in xs)
    s4 = sum(x * x * x * x for x in xs)
    t0 = sum(ys)
    t1 = sum(x * y for x, y in zip(xs, ys))
    t2 = sum(x * x * y for x, y in zip(xs, ys))
    a = [[s0, s1, s2, t0], [s1, s2, s3, t1], [s2, s3, s4, t2]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        for r in range(col + 1, 3):
            f = a[r][col] / a[col][col]
            for c in range(col, 4):
                a[r][c] -= f * a[col][c]
    coef = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = a[r][3] - sum(a[r][c] * coef[c] for c in range(r + 1, 3))
        coef[r] = s / a[r][r]
    return tuple(coef)


# ------------------------------------------------------------------ classify

def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    if n < 4:
        return ("insufficient_data", None)

    # 1. floor / active split
    active_idx = floor_split(ts, vs)
    if active_idx is None:
        active_idx = list(range(n))
    active_idx.sort(key=lambda i: ts[i])
    ats = [ts[i] for i in active_idx]
    avals = [vs[i] for i in active_idx]
    na = len(ats)

    # 2. rules A / B
    if na < 15 or (ats[-1] - ats[0]) < 14.0:
        return ("insufficient_data", None)

    # 3. glitches (kept for counts / timestamps, dropped for levels)
    bad = find_glitches(avals)
    cts = [t for t, b in zip(ats, bad) if not b]
    cvals = [v for v, b in zip(avals, bad) if not b]
    if len(cts) < 4:
        return ("insufficient_data", None)

    # 4. smoothing and baseline levels
    btime, bval = smooth_bins(cts, cvals)
    nb = len(btime)
    if nb < 2:
        return ("no_change", None)
    first10 = [bval[i] for i in range(nb) if btime[i] < btime[0] + 10.0]
    q25 = max(1, int(math.ceil(0.25 * nb)))
    firstq = bval[:q25]
    b0 = max(_med(first10) if first10 else _med(firstq), _med(firstq))
    last14 = [bval[i] for i in range(nb) if btime[i] > btime[-1] - 14.0]
    b1 = _med(last14) if last14 else bval[-1]
    if b0 <= 0 or b1 <= 0:
        return ("no_change", None)
    log_b0 = _log(b0)
    pre_logs = [_log(v) for v in firstq]
    sigma = _med([abs(x - log_b0) for x in pre_logs])
    sigma = min(0.35, max(0.02, sigma))
    delta = _log(b1 / b0)
    if os.environ.get("VIB_DEBUG"):
        sys.stderr.write(
            "B0=%.4g B1=%.4g sigma=%.3f delta=%.3f nbins=%d nact=%d\n"
            % (b0, b1, sigma, delta, nb, na)
        )

    tight = b0 * math.exp(max(0.15, 2.0 * sigma))
    elev = b0 * math.exp(max(0.25, 3.0 * sigma))

    # 5. spike first
    spike = _spike_raw(cts, cvals, b0, btime, bval, sigma, tight)
    if spike is None:
        spike = _spike_smooth(btime, bval, b0, sigma)
    if spike is not None:
        peak_log = _log(spike[2] / b0)
        if delta < 0.35 or peak_log - delta > 0.5:
            return ("spike_recovery", spike[0])

    # 6. rule C (independent of delta)
    if _rule_c(ats, cts, cvals, b0, sigma, tight, elev):
        return ("insufficient_data", None)

    # 7. sustained change
    if delta > 0.15:
        res = _sustained(btime, bval, b0, sigma, delta, cts, cvals)
        if res is not None:
            label, onset = res
            onset = min(max(onset, ts[0]), ts[-1])
            return (label, round(float(onset), 4))

    # 8. otherwise no change
    return ("no_change", None)


def _spike_raw(cts, cvals, b0, btime, bval, sigma, tight):
    """Detector (a): clusters of raw readings above 1.35x B0.

    Returns (onset, peak_time, peak_value) or None.
    """
    thr = 1.35 * b0
    n = len(cts)
    i = 0
    while i < n:
        if cvals[i] > thr:
            j = i
            while j + 1 < n and cvals[j + 1] > thr:
                j += 1
            if j - i + 1 >= 3:
                span = cts[j] - cts[i]
                cluster = cvals[i : j + 1]
                peak = max(cluster)
                med = _med(cluster)
                if 1.0 <= span <= 10.0 and peak > 1.57 * b0 and med > 1.42 * b0:
                    # pre / post levels from the neighbouring readings by
                    # index (a long blank gap must not hide the recovery)
                    pre = cvals[max(0, i - 14) : i]
                    post = cvals[j + 1 : j + 15]
                    if len(post) < 3:
                        # no recovery observed: a spike must show
                        # elevation and recovery after the cluster
                        i = j + 1
                        continue
                    pre_level = _med(pre) if pre else b0
                    post_level = _med(post) if post else b0
                    if pre_level > 0 and post_level > 0:
                        if abs(_log(post_level / pre_level)) <= 0.35 and (
                            _log(peak / post_level) > 0.5
                        ):
                            onset = _spike_onset(
                                btime, bval, tight, cts[i], cts, cvals, thr
                            )
                            return (onset, cts[i], peak)
            i = j + 1
        else:
            i += 1
    return None


def _spike_smooth(btime, bval, b0, sigma):
    """Detector (b): smoothed regions above B0*e^max(0.22, 3 sigma).

    Returns (onset, peak_time, peak_value) or None.
    """
    thr = b0 * math.exp(max(0.22, 3.0 * sigma))
    n = len(btime)
    i = 0
    while i < n:
        if bval[i] > thr:
            j = i
            while j + 1 < n and bval[j + 1] > thr:
                j += 1
            count = j - i + 1
            span = btime[j] - btime[i]
            peak = max(bval[i : j + 1])
            if (
                count >= 4
                and span >= 1.0
                and _log(peak / b0) >= 0.45
            ):
                slo = j + 1
                shi = min(n, j + 15)
                settled_vals = bval[slo:shi]
                if settled_vals:
                    settled = _med(settled_vals)
                    if (
                        settled > 0
                        and abs(_log(settled / b0)) <= 0.35
                        and _log(peak / settled) > 0.4
                    ):
                        onset = _spike_onset_bin(
                            btime, bval, b0, sigma, i, j
                        )
                        return (onset, btime[i], peak)
            i = j + 1
        else:
            i += 1
    return None


def _last_baseline_bin(btime, bval, tight, before_t):
    """Time of the last bin at or before before_t at baseline level."""
    t = None
    for bt, bv in zip(btime, bval):
        if bt <= before_t and bv <= tight:
            t = bt
    return t


def _spike_onset(btime, bval, tight, first_t, cts, cvals, thr):
    last_base = _last_baseline_bin(btime, bval, tight, first_t)
    if last_base is None:
        return round(float(first_t - 1.0), 4)
    gap = first_t - last_base
    if gap > 7.0:
        return round(float(first_t - 1.0), 4)
    return round(float((last_base + first_t) / 2.0), 4)


def _spike_onset_bin(btime, bval, b0, sigma, i, j):
    tight = b0 * math.exp(max(0.15, 2.0 * sigma))
    first_t = btime[i]
    last_base = _last_baseline_bin(btime, bval, tight, first_t)
    if last_base is None:
        return round(float(first_t - 1.0), 4)
    gap = first_t - last_base
    if gap > 7.0:
        return round(float(first_t - 1.0), 4)
    return round(float((last_base + first_t) / 2.0), 4)


def _rule_c(ats, cts, cvals, b0, sigma, tight, elev):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated readings and a time formula under 7 days."""
    n = len(cts)
    j = -1
    for i in range(n - 1):
        if cvals[i] <= tight and cvals[i + 1] <= tight:
            j = i
    if j < 0:
        return False
    tail_idx = [k for k in range(j + 2, n) if cvals[k] > elev]
    if not (2 <= len(tail_idx) <= 5):
        return False
    # the tail must reach the last active reading
    if cvals[-1] <= elev:
        return False
    tvals = [cvals[k] for k in tail_idx]
    if _med(tvals) <= b0 * math.exp(max(0.30, 3.0 * sigma)):
        return False
    if tvals[-1] <= b0 * math.exp(max(0.30, 2.0 * sigma)):
        return False
    if tvals[-1] < 0.55 * tvals[0]:
        return False
    t_last = ats[-1]
    t_first_tail = cts[tail_idx[0]]
    before = [t for t in ats if t < t_first_tail]
    t_last_pre = max(before) if before else cts[j + 1]
    return (t_last - (t_last_pre + t_first_tail) / 2.0) < 7.0


def _sustained(btime, bval, b0, sigma, delta, cts, cvals):
    """Sustained change (delta > 0.15 log). Returns (label, onset)."""
    n = len(btime)
    thr_on = b0 * math.exp(0.3 * delta)
    thr_stay = b0 * math.exp(max(0.25 * delta, 3.0 * sigma))
    trans = -1
    for k in range(n):
        if bval[k] >= thr_on:
            wlo = bisect.bisect_left(btime, btime[k])
            whi = bisect.bisect_right(btime, btime[k] + 15.0)
            win = bval[wlo:whi]
            if win and _med(win) >= thr_stay:
                trans = k
                break
    if trans < 0:
        for k in range(n):
            if bval[k] >= thr_on:
                trans = k
                break
    if trans < 0:
        return None

    tight = b0 * math.exp(max(0.15, 2.0 * sigma))
    t_lo = None
    for m in range(trans - 1, -1, -1):
        if bval[m] <= tight:
            t_lo = btime[m]
            break
    if t_lo is None:
        t_lo = btime[trans - 1] if trans > 0 else btime[trans]

    hi_thr = b0 * math.exp(0.8 * delta)
    t_hi = None
    for m in range(trans, n):
        if bval[m] >= hi_thr:
            t_hi = btime[m]
            break
    if t_hi is None:
        mx = max(range(trans, n), key=lambda m: bval[m])
        t_hi = btime[mx]

    lo_lv = b0 * math.exp(0.1 * delta)
    hi_lv = b0 * math.exp(0.7 * delta)
    pts = [
        (btime[m], bval[m])
        for m in range(n)
        if t_lo <= btime[m] <= t_hi and lo_lv <= bval[m] <= hi_lv
    ]
    ests = []
    if len(pts) >= 2:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        fit = _linfit(xs, ys)
        if fit is not None:
            a, b = fit
            if b > 0:
                est = (b0 - a) / b
                if t_lo - 5.0 <= est <= t_hi:
                    ests.append(est)
        lys = [_log(y) for y in ys]
        fit = _linfit(xs, lys)
        if fit is not None:
            a, b = fit
            if b > 0:
                est = (_log(b0) - a) / b
                if t_lo - 5.0 <= est <= t_hi:
                    ests.append(est)
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        lys = [_log(p[1]) for p in pts]
        quad = _quadfit(xs, lys)
        if quad is not None:
            a, b, c = quad
            est = _quad_cross(a, b, c, _log(b0), t_lo - 5.0, t_hi)
            if est is not None:
                ests.append(est)
    onset_fit = sum(ests) / len(ests) if ests else None
    mid = (t_lo + t_hi) / 2.0
    onset = onset_fit if onset_fit is not None else mid

    # step vs rise
    post = [(btime[m], bval[m]) for m in range(n) if btime[m] > t_hi]
    rise = False
    if len(post) >= 4:
        h = len(post) // 2
        first = [v for _, v in post[:h]]
        second = [v for _, v in post[h:]]
        if _med(second) > 0 and _med(first) > 0:
            if _log(_med(second) / _med(first)) > 0.10:
                rise = True
    active_time = 0.0
    prev = None
    for m in range(n):
        if t_lo <= btime[m] <= t_hi:
            if prev is not None:
                gap = btime[m] - prev
                if gap <= 7.0:
                    active_time += gap
            prev = btime[m]
    post_span = btime[-1] - onset
    if post_span > 0 and active_time > 0.4 * post_span:
        rise = True
    if active_time > 8.0:
        rise = True

    if rise:
        return ("sustained_rise", onset)
    if t_hi - t_lo > 7.0:
        return ("step_stable", t_hi - 1.0)
    return ("step_stable", mid)


def _quad_cross(a, b, c, target, lo, hi):
    """Smallest root of a + b*t + c*t^2 = target inside [lo, hi], or None."""
    if abs(c) < 1e-12:
        if abs(b) < 1e-12:
            return None
        t = (target - a) / b
        return t if lo <= t <= hi else None
    disc = b * b - 4.0 * c * (a - target)
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    roots = [(-b - sq) / (2.0 * c), (-b + sq) / (2.0 * c)]
    roots = [t for t in roots if lo <= t <= hi]
    if not roots:
        return None
    return min(roots)


# ---------------------------------------------------------------------- main

def process_one(data):
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main(argv):
    if len(argv) == 3:
        # single file mode: main.py <input> <output>
        with open(argv[1], "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        out = process_one(data)
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        out = process_one(data)
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as f:
            f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
