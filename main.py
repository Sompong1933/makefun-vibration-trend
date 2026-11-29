"""Classify a vibration series and estimate when its baseline changed.

Reads each .in file in MAKEFUN_INPUT_DIR (one JSON line with keys
"timestamps" and "values", irregularly sampled elapsed days) and writes
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR. Python 3.13 stdlib only, deterministic, no network.

Method (all in log10 amplitude):
  1. Split off low inactive "floor" readings at the largest gap in the
     sorted log values, skipping gaps that are really a spike/step
     feature (a minority high cluster surrounded in time by the low one).
  2. Drop isolated sensor glitches (a reading far from both its preceding
     and following neighbours); glitches still count as active readings.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data regardless of shape.
  4. Find the best upward change point with a prefix-sum scan (means),
     verified with medians; refine the onset by walking back to the
     first reading whose forward windows are clearly above baseline.
  5. Shape the post-onset period: a peak that recovers toward baseline
     is spike_recovery; a level that keeps climbing is sustained_rise;
     otherwise step_stable.
  6. With no confirmed change, a clear departure confined to the last
     2-5 elevated readings (and under 7 days from its midpoint to the
     last active reading) is insufficient_data (rule C).
"""
import json
import math
import os
from statistics import median

MIN_EFFECT = 0.07   # log10: ~17% level shift counts as a real change
FLOOR_GAP = 0.15    # log10 gap that separates floor readings from active
GLITCH = 0.35       # log10 deviation from both neighbour medians


def med(a):
    return median(a)


def floor_threshold(t, y):
    """Log threshold above which readings are active, or None."""
    n = len(y)
    s = sorted(y)
    gaps = sorted(((s[i + 1] - s[i], i) for i in range(n - 1)), reverse=True)
    for g, gi in gaps:
        if g < FLOOR_GAP:
            return None
        lo = [i for i in range(n) if y[i] <= s[gi]]
        hi = [i for i in range(n) if y[i] > s[gi]]
        # A high side of a few readings is outliers (glitches, a brief
        # transient) or a small feature, not the active series: skip it.
        if len(hi) <= 4:
            continue
        if hi and len(hi) < len(lo):
            # A minority high cluster surrounded in time by the low one
            # is a spike/step feature, not a floor/active split: skip it.
            his = set(hi)
            seq = [1 if i in his else 0 for i in sorted(range(n), key=lambda i: t[i])]
            trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
            flo, fhi = min(t[i] for i in hi), max(t[i] for i in hi)
            if trans <= 3 and any(t[i] < flo for i in lo) and any(t[i] > fhi for i in lo):
                continue
        # A clean low prefix only a few times below the high side is a
        # step/spike's low regime, not a floor: skip it.
        if max(t[i] for i in lo) < min(t[i] for i in hi):
            if min(y[i] for i in hi) - max(y[i] for i in lo) < math.log10(4):
                continue
        # The low set may itself hide floor + a tight upper cluster when
        # a big abrupt step's gap beat the floor gap: re-split there.
        if len(lo) >= 8:
            ls = sorted(y[i] for i in lo)
            lg, lgi = max(((ls[i + 1] - ls[i], i) for i in range(len(ls) - 1)),
                          default=(0.0, -1))
            if lg >= 0.3 and lgi >= 0:
                up = ls[lgi + 1:]
                if len(up) >= 6 and up[-1] - up[0] <= 0.3:
                    return (ls[lgi] + ls[lgi + 1]) / 2
        return (s[gi] + s[gi + 1]) / 2
    return None


def glitch_flags(y):
    n = len(y)
    bad = [False] * n
    for i in range(n):
        p = y[max(0, i - 4):i]
        q = y[i + 1:i + 5]
        devs = []
        if p:
            devs.append(y[i] - med(p))
        if q:
            devs.append(y[i] - med(q))
        if len(devs) == 2:
            if abs(devs[0]) > GLITCH and abs(devs[1]) > GLITCH and devs[0] * devs[1] > 0:
                bad[i] = True
        elif devs and abs(devs[0]) > GLITCH:
            bad[i] = True
        # A low/high outlier whose index neighbours are outliers too (a
        # sparse active stretch) still stands out against the combined
        # neighbourhood around it.
        if not bad[i]:
            w = y[max(0, i - 4):i] + y[i + 1:i + 5]
            if len(w) >= 3 and abs(y[i] - med(w)) > 0.5:
                bad[i] = True
    return bad


def noise_sigma(cy):
    d = [cy[i + 1] - cy[i] for i in range(len(cy) - 1)]
    sig = 0.05
    if d:
        md = med(d)
        sig = 1.4826 * med([abs(x - md) for x in d]) / math.sqrt(2)
    res = []
    for i in range(len(cy)):
        w = cy[max(0, i - 3):i] + cy[i + 1:i + 4]
        if w:
            res.append(cy[i] - med(w))
    if res:
        mr = med(res)
        sig2 = 1.4826 * med([abs(x - mr) for x in res])
        sig = min(sig, sig2) if sig else sig2
    return max(0.01, min(sig or 0.05, 0.15))


def linreg(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 1.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in resid) / max(1, n - 2)
    return slope, math.sqrt(s2 / sxx) if sxx else 1.0


def bump_spike(ct, cy):
    """Index of the first reading of a genuine spike, or None.

    A spike is a multi-reading, multi-day elevation over the trailing
    baseline that then recovers toward it. A step or a rise never
    recovers, so the recovery check tells them apart; a brief restart
    transient fails the run length/span.
    """
    n = len(cy)
    for j in range(6, n):
        pre = cy[max(0, j - 20):j]
        if len(pre) < 6:
            continue
        base = med(pre)
        if cy[j] <= base + math.log10(1.35):
            continue
        k = j
        dips = 0
        while k < n:
            if cy[k] > base + math.log10(1.35):
                k += 1
                dips = 0
            else:
                dips += 1
                if dips > 1:
                    break
                k += 1
        while k > j and cy[k - 1] <= base + math.log10(1.35):
            k -= 1
        if k - j < 3 or ct[k - 1] - ct[j] < 1:
            continue
        after = cy[k:k + 10]
        if len(after) < 4:
            continue
        # Recovery is judged against the level before the bump, not the
        # trailing baseline, and against the run itself: a noisy step
        # plateau is far above its own pre-step level and never drops
        # from the run level, a real spike recovers toward its baseline.
        ref = med(cy[:j])
        if med(after) <= ref + math.log10(1.5) and med(after) <= med(cy[j:k]) - math.log10(1.35):
            return j
    return None


def classify(t, v):
    y = [math.log10(x) for x in v]
    thr = floor_threshold(t, y)
    act = [i for i in range(len(t)) if thr is None or y[i] > thr]
    if len(act) < 15:
        return "insufficient_data", None
    ta = [t[i] for i in act]
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    ya = [y[i] for i in act]
    bad = glitch_flags(ya)
    ct = [ta[i] for i in range(len(ta)) if not bad[i]]
    cy = [ya[i] for i in range(len(ta)) if not bad[i]]
    if len(cy) < 15 or ct[-1] - ct[0] < 14:
        return "insufficient_data", None
    sig = noise_sigma(cy)
    j = bump_spike(ct, cy)
    if j is not None:
        start = (ct[j - 1] + ct[j]) / 2 if j > 0 else ct[0]
        return "spike_recovery", round(start, 4)
    n = len(cy)
    pre = [0.0]
    for val in cy:
        pre.append(pre[-1] + val)
    best = None
    for k in range(1, n):
        if k < 6 or n - k < 7:
            continue
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        eff = (pre[n] - pre[k]) / (n - k) - pre[k] / k
        if eff < MIN_EFFECT:
            continue
        z = eff / (sig * math.sqrt(1 / k + 1 / (n - k)))
        if best is None or z > best[0]:
            best = (z, k, eff)
    if best and best[0] >= 4:
        k = best[1]
        if med(cy[k:]) - med(cy[:k]) >= MIN_EFFECT:
            return shape_change(ct, cy, k, sig)
    return tail_check(ta, ct, cy, sig)


def shape_change(ct, cy, k, sig):
    base = med(cy[:max(6, k // 2)])
    # The onset is where the level first departs: a fraction of the whole
    # change (the rise starts from the baseline, so the first slice of the
    # effect is near the true onset), floored so baseline wobble alone
    # cannot trigger it.
    effect = med(cy[k:]) - med(cy[:k])
    thr = max(0.06, min(0.15 * effect, 0.10))
    # Walk back from the split: the onset is the earliest reading whose
    # forward windows stay elevated, allowing several noisy dips.
    onset = k
    run = 0
    for j in range(k, -1, -1):
        w3 = cy[j:j + 3]
        w5 = cy[j:j + 5]
        ok = len(w3) >= 2 and med(w3) > base + thr and (len(w5) < 3 or med(w5) > base + thr)
        if ok:
            onset = j
            run = 0
        else:
            run += 1
            if run > 4:
                break
    start = (ct[onset - 1] + ct[onset]) / 2 if onset > 0 else ct[0]
    post = cy[onset:]
    pt = ct[onset:]
    base = med(cy[:onset]) if onset >= 6 else base
    peak = -1e18
    peak_i = 0
    for i in range(max(1, len(post) - 4)):
        m = med(post[i:i + 5])
        if m > peak:
            peak, peak_i = m, i
    end = med(post[-7:])
    m = len(post)
    skip = max(1, m // 10)
    early = med(post[skip:skip + max(1, m // 4)]) if m > skip else med(post)
    xs, ys = pt[skip:], post[skip:]
    slope, se = linreg(xs, ys)
    span = (pt[-1] - pt[0]) if len(pt) > 1 else 0.0
    # Spike: a genuine multi-reading, multi-day elevation that peaks well
    # above the levels before and after it, then recovers toward baseline.
    # A brief overshoot on a step, or noise on a plateau, fails the run
    # or the before/after level test.
    elev = math.log10(1.35)
    if peak - base >= elev:
        lo = peak_i
        gap = 0
        while lo > 0:
            if post[lo - 1] > base + elev:
                lo -= 1
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
                lo -= 1
        hi = peak_i + 5
        gap = 0
        while hi < len(post):
            if post[hi] > base + elev:
                hi += 1
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
                hi += 1
        if hi - lo >= 4 and pt[min(hi - 1, len(pt) - 1)] - pt[lo] >= 2 and len(post) - hi >= 4:
            pre_level = med(post[:lo]) if lo >= 3 else base
            post_level = med(post[hi:])
            if peak - pre_level >= elev and peak - post_level >= elev and post_level - base <= elev:
                return "spike_recovery", round(start, 4)
    if end - early >= math.log10(1.22) or (slope > 0 and slope * span >= 0.10 and slope > 3 * se):
        return "sustained_rise", round(start, 4)
    return "step_stable", round(start, 4)


def tail_check(ta, ct, cy, sig):
    bulk = cy[:-8] if len(cy) > 16 else cy[:max(1, len(cy) // 2)]
    base = med(bulk)
    j = len(cy)
    while j > 0 and cy[j - 1] > base + MIN_EFFECT:
        j -= 1
    tail = cy[j:]
    if 2 <= len(tail) <= 5:
        first_tail_t = ct[j]
        pre_t = [x for x in ta if x < first_tail_t]
        if pre_t:
            mid = (pre_t[-1] + first_tail_t) / 2
            if ta[-1] - mid < 7:
                early = med(cy[:max(6, len(cy) // 4)])
                if not (abs(med(tail) - early) <= MIN_EFFECT and early - base >= MIN_EFFECT):
                    return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for fn in sorted(os.listdir(ind)):
        if not fn.endswith(".in"):
            continue
        try:
            with open(os.path.join(ind, fn), encoding="utf-8") as f:
                d = json.load(f)
            label, onset = classify(d["timestamps"], d["values"])
        except Exception:
            label, onset = "no_change", None
        with open(os.path.join(outd, fn[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
