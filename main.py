"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line {timestamps, values} from MAKEFUN_INPUT_DIR and writes
one JSON line {label, onset_time} to MAKEFUN_OUTPUT_DIR. Pure stdlib.
"""
import bisect
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

def med(xs):
    return statistics.median(xs) if xs else 0.0

def out(label, onset=None):
    return {"label": label, "onset_time": onset}

def classify(t, v):
    n = len(t)
    if n < 4:
        return out("insufficient_data")
    # ---- 1. split log-values into clusters at large gaps -------------
    lg = [math.log10(x) if x > 0 else -9.0 for x in v]
    order = sorted(range(n), key=lambda i: lg[i])
    slg = [lg[i] for i in order]
    cuts = [0]
    for i in range(1, n):
        if slg[i] - slg[i - 1] >= 0.15:
            cuts.append(i)
    cuts.append(n)
    clusters = []
    for a, b in zip(cuts, cuts[1:]):
        idx = order[a:b]
        clusters.append((idx, med([v[i] for i in idx]),
                         min(t[i] for i in idx), max(t[i] for i in idx)))
    # merge a tiny top cluster down (likely glitches, not a regime)
    while len(clusters) > 1 and len(clusters[-1][0]) < 3:
        idx = clusters[-2][0] + clusters[-1][0]
        clusters[-2] = (idx, med([v[i] for i in idx]),
                        min(t[i] for i in idx), max(t[i] for i in idx))
        clusters.pop()
    top = clusters[-1]
    top_med = top[1]
    top_span = top[3] - top[2]
    inactive = [False] * n
    if len(clusters) > 1 and top_med > 0:
        for idx, cm, tmn, tmx in clusters[:-1]:
            if cm >= 0.30 * top_med:
                continue
            inter = max(tmn, top[2]) < min(tmx, top[3])
            clean = tmx <= top[2] or tmn >= top[3]
            cmax = max(v[i] for i in idx)
            cmin_top = min(v[i] for i in top[0])
            # clusters strictly above this one AND later in time:
            # a fast rise is a smooth progression of later clusters;
            # a floor block has an earlier cluster at the same level
            # as the later ones (the baseline before and after it)
            above = [c[1] for c in clusters
                     if c[1] > cm and c[2] >= tmx]
            above.sort()
            smooth = (len(above) >= 2 and all(
                above[j + 1] < 4.0 * above[j]
                for j in range(len(above) - 1))) or \
                (top[0] and max(v[i] for i in top[0]) >
                 2.0 * min(v[i] for i in top[0]))
            if (inter and top_span >= 14.0) or \
               (clean and cmin_top > 0 and cmax < 0.10 * cmin_top
                and not smooth):
                for i in idx:
                    inactive[i] = True
    # ---- 2. local low-outlier pass: isolated reading far below both
    # immediate active neighbours (alternating floor readings) ---------
    act_idx = [i for i in range(n) if not inactive[i]]
    for pos in range(1, len(act_idx) - 1):
        i = act_idx[pos]
        a, b = act_idx[pos - 1], act_idx[pos + 1]
        if v[a] > 2.5 * v[i] and v[b] > 2.5 * v[i]:
            inactive[i] = True
    # local floor pass: a reading far below the nearby active level
    # (catches floor readings whose value gap to active is too small
    # for the cluster split). Two iterations, strided medians.
    for _ in range(2):
        act = [i for i in range(n) if not inactive[i]]
        at = [t[i] for i in act]
        for pos, i in enumerate(act):
            lo = bisect.bisect_left(at, t[i] - 3.0)
            hi = bisect.bisect_right(at, t[i] + 3.0)
            # neighbours on each side (stride-sampled, cap ~12 each);
            # a reading is floor only if BOTH sides sit well above it
            # (a recovery reading after a spike has a high side only)
            bef = [v[act[q]] for q in range(lo, pos,
                                            max(1, (pos - lo) // 12 or 1))]
            aft = [v[act[q]] for q in range(pos + 1, hi,
                                            max(1, (hi - pos - 1) // 12 or 1))]
            if len(bef) >= 2 and len(aft) >= 2 and \
                    v[i] < 0.38 * med(bef) and v[i] < 0.38 * med(aft):
                inactive[i] = True
    active_all = [i for i in range(n) if not inactive[i]]
    # ---- 3. rules A / B (glitches count as active readings) --------
    if len(active_all) < 15:
        return out("insufficient_data")
    ta = [t[i] for i in active_all]
    if ta[-1] - ta[0] < 14.0:
        return out("insufficient_data")
    # ---- 4. glitch removal for shape analysis ----------------------
    clean = []
    m = len(active_all)
    for pos, i in enumerate(active_all):
        nb = []
        for q in (pos - 2, pos - 1, pos + 1, pos + 2):
            if 0 <= q < m:
                nb.append(v[active_all[q]])
        if len(nb) >= 2 and max(nb) < 2.0 * min(nb):
            nm = med(nb)
            if nm > 0 and (v[i] > 2.2 * nm or v[i] < 0.45 * nm):
                continue
        clean.append(i)
    if len(clean) < 10:
        clean = active_all
    tc = [t[i] for i in clean]
    vc = [v[i] for i in clean]
    nc = len(clean)
    t0, t1 = tc[0], tc[-1]
    span = t1 - t0
    # ---- 5. baseline from raw early readings ------------------------
    early_vals = [x for tt, x in zip(tc, vc) if tt <= t0 + 20.0]
    if len(early_vals) < 6:
        early_vals = vc[:min(10, nc)]
    b0 = med(early_vals)
    first8 = med(vc[:min(8, nc)])
    if first8 > 0 and b0 > 1.25 * first8:
        b0 = first8
    # trim a brief early transient out of the baseline estimate:
    # drop the few readings far above/below the first readings' level
    if len(early_vals) >= 6:
        m6 = med(early_vals[:6])
        hi = [x for x in early_vals if x > 1.3 * m6]
        lo = [x for x in early_vals if x < 0.7 * m6]
        if m6 > 0 and len(hi) + len(lo) <= 0.25 * len(early_vals):
            kept = [x for x in early_vals
                    if 0.7 * m6 <= x <= 1.3 * m6]
            if kept:
                b0 = med(kept)
    if b0 <= 0:
        return out("no_change")
    old_level = sorted(early_vals)[max(0, len(early_vals) // 4 - 1)] \
        if early_vals else b0
    # binned smoothed levels (shape tests only)
    bw = min(5.0, max(0.5, span / 90.0))
    nbins = max(1, int(math.ceil(span / bw)) + 1)
    bins = [[] for _ in range(nbins)]
    for tt, vv in zip(tc, vc):
        j = min(nbins - 1, int((tt - t0) / bw))
        bins[j].append(vv)
    bc, bl = [], []
    for j, b in enumerate(bins):
        if b:
            bc.append(t0 + (j + 0.5) * bw)
            bl.append(med(b))
    nb = len(bc)
    # centred median over a +-4-day TIME window (a fixed bin count
    # spans far too much time across a sampling gap)
    sm = []
    for j in range(nb):
        lo = bisect.bisect_left(bc, bc[j] - 4.0 * bw)
        hi = bisect.bisect_right(bc, bc[j] + 4.0 * bw)
        sm.append(med(bl[lo:hi]))
    # rule C (early): a NEW departure confined to the last 7 days
    # -- 2-5 clearly-elevated readings there, with the level before
    # them at baseline. (A step/rise is not new: its pre-window is
    # already elevated; a spike recovery is not clear: its level is
    # only ~1.3x baseline.)
    win = [(tt, vv) for tt, vv in zip(tc, vc) if tt >= ta[-1] - 7.0]
    elev = [(tt, vv) for tt, vv in win if vv > b0 * 1.35]
    if 2 <= len(elev) <= 5:
        fe = elev[0][0]
        pre_w = [vv for tt, vv in zip(tc, vc)
                 if fe - 14.0 <= tt < fe]
        if pre_w and med(pre_w) <= b0 * 1.16:
            ev = [vv for _, vv in elev]
            last_w = win[-1][1]
            if last_w < 0.85 * max(ev) and last_w <= b0 * 1.16:
                return out("no_change")
            return out("insufficient_data")
    # ---- 6. departure scan: raw pre/post 6-reading medians ----------
    dep = -1
    for i in range(6, nc):
        post_n = min(6, nc - i)
        if post_n < 2:
            break
        pre = med(vc[i - 6:i])
        post = med(vc[i:i + post_n])
        if pre <= 0 or post <= b0 * 1.16 or post <= pre * 1.10:
            continue
        if sum(1 for x in vc[i:i + post_n] if x > pre * 1.05) < \
                (2 * post_n + 2) // 3:
            continue
        # reject a departure if the level returns most of the way
        # to the pre-level within 3 weeks (an oscillation phase, not
        # a change); skip the first 5 days (the transition itself)
        lo_i = bisect.bisect_right(tc, tc[i] + 5.0)
        hi_i = bisect.bisect_right(tc, tc[i] + 21.0)
        band = pre + 0.05 * (post - pre)
        back = 0
        run = 0
        for x in vc[lo_i:hi_i]:
            run = run + 1 if x < band else 0
            back = max(back, run)
        if back >= 3:
            continue
        dep = i
        break
    if dep < 0:
        sp = spike_scan(tc, vc, b0)
        if sp is not None:
            return sp
        return out("no_change")
    k = dep
    # slope test: first index where the level starts a sustained climb
    # (flat before, clearly rising after) -- pins a rise onset that a
    # pre/post median test can only catch late, or catch early on an
    # operating-level oscillation.
    slope_dep = rise_onset(tc, vc, b0, k)
    # refined first clearly-elevated reading (for abrupt onsets)
    pre_k = med(vc[max(0, k - 6):k]) if k > 0 else b0
    k2 = k
    thr = max(pre_k * 1.25, b0 * 1.25) if pre_k > 0 else b0 * 1.25
    for j in range(max(0, k - 3), min(nc, k + 7)):
        if vc[j] > thr and any(vc[q] > pre_k * 1.10
                               for q in range(j + 1, min(nc, j + 3))):
            k2 = j
            break
    t_post = tc[k]
    t_pre = tc[k - 1] if k > 0 else tc[0]

    late = [sm[j] for j in range(nb) if bc[j] >= t1 - 14.0] if nb else []
    end_level = med(late) if late else sm[-1] if sm else vc[-1]
    raw_peak = max(vc[k:]) if k < nc else vc[-1]
    rec_level = b0 + 0.25 * (raw_peak - b0)
    recovered = end_level <= rec_level
    # contiguous elevated run from the first elevated reading at/after
    # k (allow 1 gap reading)
    run_idx = []
    rs = None
    for i in range(k, nc):
        if vc[i] > b0 * 1.35:
            rs = i
            break
    if rs is not None:
        gap = 0
        for i in range(rs, nc):
            if vc[i] > b0 * 1.35:
                run_idx.append(i)
                gap = 0
            else:
                gap += 1
                if gap >= 2:
                    break
    # ---- 7. shape classification ------------------------------------
    label = None
    if recovered and raw_peak >= b0 * 1.5 and len(run_idx) >= 2 and \
            run_idx and tc[run_idx[-1]] - tc[run_idx[0]] >= 0.2:
        label = "no_change" if transient(run_idx, tc, vc) or \
            recurring_runs(tc, vc, b0) else "spike_recovery"
    elif end_level > b0 * 1.16:
        if regime_return(vc, tc, k, end_level):
            label = "no_change"
        elif old_level_persists(vc, tc, old_level, end_level):
            label = "no_change"
        else:
            # a step reaches half its new level within days of the
            # first clearly-elevated reading; a rise takes much
            # longer (a drifting step plateau must not look like one).
            # t50 from a 3-reading running median on the raw readings.
            target50 = b0 + 0.5 * (end_level - b0)
            t50 = None
            for i in range(k2, nc - 2):
                if med(vc[i:i + 3]) >= target50:
                    t50 = tc[i]
                    break
            if t50 is not None and t1 > tc[k2]:
                frac = (t50 - tc[k2]) / (t1 - tc[k2])
                label = "step_stable" if frac < 0.12 \
                    else "sustained_rise"
            else:
                mid_t = t_post + 0.5 * (t1 - t_post)
                mid_vals = [sm[j] for j in range(nb)
                            if bc[j] >= mid_t - bw and bc[j] <= mid_t + bw]
                mid_level = med(mid_vals) if mid_vals else end_level
                if end_level > 0 and \
                        (end_level - mid_level) / end_level > 0.15:
                    label = "sustained_rise"
                else:
                    label = "step_stable"
    else:
        if raw_peak >= b0 * 1.5 and len(run_idx) >= 2 and run_idx and \
                tc[run_idx[-1]] - tc[run_idx[0]] >= 0.2 and \
                not transient(run_idx, tc, vc) and \
                not recurring_runs(tc, vc, b0):
            label = "spike_recovery"
        elif raw_peak >= b0 * 1.5 and len(run_idx) >= 2:
            # a clear departure confined to the very end (2-5
            # elevated readings, last active < 7 days after the
            # departure midpoint): rule C, not a confirmed change
            post_n = sum(1 for tt in ta if tt >= t_post)
            if post_n <= 5 and ta[-1] - 0.5 * (t_pre + t_post) < 7.0:
                tail = vc[k:]
                if len(tail) >= 2 and tail[-1] < 0.85 * max(tail):
                    label = "no_change"
                else:
                    return out("insufficient_data")
            else:
                label = "no_change"
        else:
            label = "no_change"
    if label == "no_change":
        return out("no_change")
    # ---- 8. onset estimation ----------------------------------------
    onset = estimate_onset(tc, vc, sm, bc, b0, end_level,
                           t_pre, t_post, k, k2, slope_dep, label, bw)
    onset = min(max(onset, t[0]), t[-1])
    # ---- 9. confirmation: pre/post support --------------------------
    pre = [tt for tt in ta if tt < onset]
    pre_n = len(pre)
    pre_span = (pre[-1] - pre[0]) if pre_n else 0.0
    post = [tt for tt in ta if tt >= onset]
    post_n = len(post)
    post_span = (post[-1] - post[0]) if post else 0.0
    if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
        return out("insufficient_data")
    # rule C: clear departure only at the very end, 2-5 elevated
    # readings, last-active minus midpoint < 7 days
    if post_n <= 5:
        mid = 0.5 * (t_pre + t_post)
        if ta[-1] - mid < 7.0:
            tail = vc[k:]
            if len(tail) >= 2 and tail[-1] < 0.85 * max(tail):
                return out("no_change")
            return out("insufficient_data")
    return out(label, round(float(onset), 4))

def recurring_runs(tc, vc, b0):
    """Two or more substantial elevated runs with similar peaks:
    the level recurs (an oscillation), it is not a one-off spike."""
    runs = []
    i = 0
    nc = len(tc)
    while i < nc:
        if vc[i] > b0 * 1.25:
            j = i
            gap = 0
            while j + 1 < nc:
                if vc[j + 1] > b0 * 1.25:
                    j += 1
                    gap = 0
                elif gap < 1:
                    gap += 1
                    j += 1
                else:
                    break
            if j - i + 1 >= 3 and tc[j] - tc[i] >= 1.0:
                runs.append(max(vc[i:j + 1]))
            i = j + 1
        else:
            i += 1
    if len(runs) < 2:
        return False
    pk = max(runs)
    return sum(1 for r in runs if r >= 0.75 * pk) >= 2

def transient(run_idx, tc, vc):
    """Decaying elevation whose peak is early in the run: a restart
    transient, not a spike."""
    if len(run_idx) < 3:
        return False
    vals = [vc[i] for i in run_idx]
    pk = max(vals)
    if vals.index(pk) > 0.4 * (len(vals) - 1):
        return False
    if vals[-1] > 0.80 * pk:
        return False
    if tc[run_idx[-1]] - tc[run_idx[0]] >= 4.0:
        return False
    return len(run_idx) < 10

def regime_return(vc, tc, k, end_level):
    """Post level matches an earlier sustained level: the series
    returned to an earlier high regime, not a new step."""
    for a in range(0, max(0, k - 5)):
        w = vc[a:a + 6]
        if len(w) < 6:
            break
        if tc[a + 5] - tc[a] < 5.0:
            continue
        if tc[a + 5] > tc[k] - 10.0:
            continue
        if abs(med(w) - end_level) <= 0.10 * end_level:
            return True
    return False

def old_level_persists(vc, tc, old_level, end_level):
    """A chunk of the late readings are still at the old low level:
    only the mix of recurring levels changed, not the level."""
    if not vc or old_level <= 0:
        return False
    t1 = tc[-1]
    late = [x for tt, x in zip(tc, vc) if tt >= t1 - 14.0]
    if len(late) < 4:
        late = vc[-max(4, len(vc) // 4):]
    tol = 0.15 * old_level
    near_old = sum(1 for x in late if abs(x - old_level) <= tol)
    near_end = sum(1 for x in late
                   if abs(x - end_level) <= 0.15 * end_level)
    return near_old >= 0.30 * len(late) and \
        near_end <= 0.60 * len(late)

def spike_scan(tc, vc, b0):
    """Raw-run spike search when the departure scan found nothing."""
    nc = len(tc)
    i = 0
    while i < nc:
        if vc[i] > b0 * 1.35:
            j = i
            while j + 1 < nc and vc[j + 1] > b0 * 1.35:
                j += 1
            run = list(range(i, j + 1))
            if len(run) >= 2 and tc[j] - tc[i] >= 0.2:
                pk = max(vc[x] for x in run)
                if pk >= b0 * 1.5 and not transient(run, tc, vc) and \
                        not recurring_runs(tc, vc, b0):
                    after = [vc[x] for x in range(j + 1, nc)]
                    if len(after) >= 3 and med(after[-5:]) <= \
                            b0 + 0.25 * (pk - b0):
                        if i >= 6 and tc[i - 1] - tc[0] >= 10.0:
                            return out("spike_recovery",
                                       round(0.5 * (tc[i - 1] + tc[i]), 4))
            i = j + 1
        else:
            i += 1
    return None

def rise_onset(tc, vc, b0, k):
    """First index where the level starts a sustained climb: flat (or
    falling) over the previous week, clearly rising over the next week.
    Only searched near the departure index k: the climb start is
    always within a few readings of it (a dense series must not pay
    a slope test per reading). Returns the index or -1."""
    nc = len(tc)
    for i in range(max(6, k - 10), min(nc, k + 60)):
        lvl = med(vc[i - 6:i])
        if lvl <= 0:
            continue
        # windows by index (bisect) + stride-sample to ~25 points so
        # dense series stay linear, not quadratic
        b0i = bisect.bisect_left(tc, tc[i] - 7.0)
        a1i = bisect.bisect_right(tc, tc[i] + 7.0)

        def _samp(lo, hi, cap=25):
            if hi - lo <= cap:
                return list(range(lo, hi))
            st = (hi - lo) / cap
            return [lo + int(q * st) for q in range(cap)]

        bef = [(tc[q], vc[q]) for q in _samp(b0i, i)]
        aft = [(tc[q], vc[q]) for q in _samp(i, a1i)]
        if len(bef) < 3 or len(aft) < 3:
            continue
        bs = ols_slope(bef)
        as_ = ols_slope(aft)
        if bs is None or as_ is None:
            continue
        if bs * 7.0 / lvl < 0.10 and as_ * 7.0 / lvl > 0.25 and \
                med([x for _, x in aft]) > lvl * 1.08 and \
                med([x for _, x in aft]) > b0 * 1.25:
            # a real climb does not come back below its starting
            # level; an oscillation upswing does, within 3 weeks
            lo_i = bisect.bisect_right(tc, tc[i])
            hi_i = bisect.bisect_right(tc, tc[i] + 21.0)
            back = sum(1 for x in vc[lo_i:hi_i] if x < lvl)
            if back >= 3:
                continue
            return i
    return -1

def ols_slope(pts):
    if len(pts) < 3:
        return None
    mx = med([p[0] for p in pts])
    my = med([p[1] for p in pts])
    den = sum((x - mx) ** 2 for x, _ in pts)
    if den <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pts) / den

def estimate_onset(tc, vc, sm, bc, b0, end_level,
                   t_pre, t_post, k, k2, slope_dep, label, bw):
    """Abrupt changes: midpoint of the bracketing readings around the
    first clearly-elevated reading. Gradual rises: the climb start
    from the slope test when it fires after the pre/post detection
    without a decisive new level in between, else back-extrapolate
    the fitted trend to the baseline."""
    pre_k = med(vc[max(0, k - 6):k]) if k > 0 else b0
    ramped = tc[k2] - tc[k] > 5.0 and k2 > k and \
        med(vc[k:k2]) > pre_k * 1.15
    if label == "spike_recovery":
        if ramped:
            return 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[0]
        p2 = tc[k2]
        p1 = tc[k2 - 1] if k2 > 0 else tc[0]
        return 0.5 * (p1 + p2)
    if label == "step_stable":
        # slow ramp? measure the transition duration
        target = b0 + 0.7 * (end_level - b0)
        t70 = None
        for i in range(k, len(tc)):
            if vc[i] >= target:
                t70 = tc[i]
                break
        if t70 is None or t70 - tc[k2] < 3.0:
            if ramped:
                return 0.5 * (tc[k - 1] + tc[k]) if k > 0 else tc[0]
            p2 = tc[k2]
            p1 = tc[k2 - 1] if k2 > 0 else tc[0]
            return 0.5 * (p1 + p2)
    # sustained_rise (or a slow-ramp step)
    if slope_dep is not None and slope_dep >= 0:
        if slope_dep > k:
            between = vc[k:slope_dep]
            # the slope test only anchors the onset when the level
            # between the departure and the climb start is still
            # near baseline (a late, noise-driven slope fire on a
            # slow rise has already climbed far above it)
            if not between or med(between) < b0 * 1.20:
                s = slope_dep
                return 0.5 * (tc[s - 1] + tc[s]) if s > 0 else tc[0]
        elif slope_dep < k:
            # climb started before the pre/post test caught it:
            # the first clearly-elevated reading anchors the onset
            p2 = tc[k2]
            p1 = tc[k2 - 1] if k2 > 0 else tc[0]
            return 0.5 * (p1 + p2)
    # gradual: fit a line to the raw readings from the departure
    # to the 70% point and extrapolate back to the baseline
    # (t70 from the smoothed bins: a single noisy reading must not
    # cut the fit window short)
    target = b0 + 0.9 * (end_level - b0)
    t70 = None
    for c, s in zip(bc, sm):
        if c >= t_post and s >= target:
            t70 = c
            break
    # fit the RAW readings over the rising phase (the binned
    # medians are too few and too noisy for a stable slope on a
    # sparse series); t70 still comes from the smoothed bins so a
    # single noisy reading cannot cut the window short
    xs = [tt for tt in tc
          if t_post <= tt <= (t70 if t70 is not None else t_post + 5)]
    ys = [vv for tt, vv in zip(tc, vc)
          if t_post <= tt <= (t70 if t70 is not None else t_post + 5)]
    if len(xs) < 3:
        return 0.5 * (t_pre + t_post)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.5 * (t_pre + t_post)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if slope <= 0:
        return 0.5 * (t_pre + t_post)
    cross = mx + (b0 - my) / slope
    return min(max(cross, t_post - 21.0), t_post + 4.0)

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        stem = f[:-3]
        try:
            with open(os.path.join(in_dir, f), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            res = classify(data["timestamps"], data["values"])
        except Exception:
            res = out("no_change")
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(res) + "\n")

if __name__ == "__main__":
    main()
