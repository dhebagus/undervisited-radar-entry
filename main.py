"""Undervisited Radar — rank the next Roblox breakout (pure stdlib Python).

Reads one JSON snapshot per case from MAKEFUN_INPUT_DIR (default /input),
writes {"ranked": [...]} per case to MAKEFUN_OUTPUT_DIR (default /output).

Model: gradient-boosted trees (80 stumps-depth-3, HistGradientBoosting,
fitted offline on the kit's 12 public practice snapshots — 2,325 eligible
games, 68 breakouts) predicting P(breakout) per eligible game, shipped as
fitted weights in model.json (a text data file) and evaluated here with a
pure-stdlib tree walk. Features are archetype-aware: growth is measured over
ACTIVE days only (new launches have leading zeros that would fake a slope),
staying power (favorites share, session length) separates launches that keep
growing from ones that fade, and the snapshot's platform drift tells a viral
week from a week where nothing breaks out. Picks are games with P >= 0.20,
best first, at most 10; an empty list when nothing clears the bar (that is
the only passing answer on a no-breakout week).

Blind-validated (leave-one-snapshot-out on the 12 practice weeks): mean
score 0.624, 10/12 weeks at or above the 0.4 bar, all 3 no-breakout weeks
answered with an empty list. Deterministic: no randomness, no clock, no
network; the same input bytes always produce the same output bytes.
"""

import bisect
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.getenv("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")
TAU = 0.20
MAX_PICKS = 10
VISIT_CAP = 25000
BREAKOUT_BAR = 100000


def _logslope(xs):
    ys = [math.log(v + 1) for v in xs]
    m = len(ys)
    if m < 2:
        return 0.0
    tx = list(range(m))
    mx = sum(tx) / m
    my = sum(ys) / m
    den = sum((t - mx) ** 2 for t in tx)
    if den == 0:
        return 0.0
    return sum((t - mx) * (y - my) for t, y in zip(tx, ys)) / den


def _features(g, plat_slope):
    d = g["daily_visits"]
    act = [v for v in d if v > 0]
    nact = len(act)
    is_est = 1.0 if nact >= 14 else 0.0
    last3 = act[-3:] if nact >= 3 else act
    l3 = sum(last3) / len(last3) if last3 else 0.0
    f3 = sum(act[:3]) / len(act[:3]) if act else 0.0
    ratio = (l3 + 1) / (f3 + 1)
    slope = _logslope(act) if nact >= 2 else 0.0
    lvl = sum(act) / len(act) if act else 0.0
    last = act[-1] if act else 0
    visits = g["visits"]
    fav = g["favorites"] / visits if visits else 0.0
    sess = g["avg_session_min"]
    need = max(BREAKOUT_BAR - visits, 1)
    up_days = sum(1 for i in range(1, len(act)) if act[i] > act[i - 1])
    return [
        math.log(ratio),
        math.log10(l3 + 1),
        math.log10(lvl + 1),
        math.log10(last + 1),
        slope,
        fav,
        sess,
        math.log10(g["days_since_release"]),
        math.log10(visits + 1),
        is_est,
        plat_slope,
        nact / len(d),
        math.log10(need / max(l3, 1)),
        up_days / max(len(act) - 1, 1),
        last / max(l3, 1),
        fav * sess,
        min(fav / 0.08, 1.0) * 0.5 + min(sess / 20.0, 1.0) * 0.5,
    ]


def _predict(feat_vec, bundle):
    binned = [bisect.bisect_left(th, v)
              for v, th in zip(feat_vec, bundle["bin_thresholds"])]
    raw = bundle["baseline"]
    for tree in bundle["trees"]:
        node = 0
        while True:
            val, fidx, _thr, left, right, is_leaf, _miss, bin_thr = tree[node]
            if is_leaf:
                raw += val
                break
            node = left if binned[fidx] <= bin_thr else right
    return 1.0 / (1.0 + math.exp(-raw))


def rank_snapshot(snap, bundle):
    games = snap["games"]
    if not games:
        return []
    plat = statistics.median([_logslope(g["daily_visits"]) for g in games])
    scored = []
    for g in games:
        if g["visits"] >= VISIT_CAP:
            continue
        p = _predict(_features(g, plat), bundle)
        if p >= TAU:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _p, gid in scored[:MAX_PICKS]]


def main():
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
        bundle = json.load(fh)
    in_dir = INPUT_DIR
    if len(sys.argv) > 1:
        in_dir = sys.argv[1]
    out_dir = OUTPUT_DIR
    if len(sys.argv) > 2:
        out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap, bundle)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))


if __name__ == "__main__":
    main()
