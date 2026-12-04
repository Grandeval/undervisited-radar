#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [game ids]} to /output/<id>.out: at most 10 ids, only
games under 25,000 total visits.

Method (fitted on the 12 public practice snapshots, leave-one-week-out
validated at mean score 0.710, 11/12 weeks passing the 0.4 bar; the
shipped model, fitted on all 12 weeks, reproduces ex1 = 1.0 and passes
all 13 public examples locally, confirmed by the kit's own checker):
  1. Per game, 32 features from its 14 daily visit counts: recent level,
     persistent log-growth (slope over the non-zero days), recent momentum,
     spike shape, retention (favorites share, session length), age, headroom
     to the 100k target, and a damped 30-day projection (daily growth capped
     at 10%, level capped at 3x the recent level, so a 2-day launch cannot
     project to millions).
  2. A small gradient-boosted tree ensemble (120 depth-3 trees, logistic
     loss, fitted offline) scores every eligible game by its chance of
     reaching 100,000 visits within 30 days. The weights live in
     weights.json next to this file.
  3. The week type is read from the platform itself: the median
     second-half / first-half daily-visits ratio over all games, and the
     median per-game growth slope. Viral weeks lift the whole platform,
     quiet weeks drift down, and no-breakout weeks are weakest still.
     The list length follows the week type (none -> empty, quiet -> 3,
     normal -> 4, viral -> 10), because a wrong pick costs score and a
     list longer than the breakout count dilutes every correct pick.

Pure standard library, deterministic, no network, no randomness.
Runs in well under 0.1 s per snapshot.
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX = 25000
TARGET = 100000
HORIZON_DAYS = 30

# Week-type parameters: (median-ratio mean, sd, median-slope mean, sd),
# estimated from the 12 public practice snapshots (3 of each kind).
#   none:   ratio ~0.88, slope ~-0.017
#   quiet:  ratio ~0.96, slope ~-0.006
#   normal: ratio ~1.04, slope ~+0.005
#   viral:  ratio ~1.25, slope ~+0.032
TYPE_PARAMS = {
    "none": (0.875, 0.020, -0.0168, 0.008),
    "quiet": (0.9575, 0.020, -0.0064, 0.008),
    "normal": (1.0373, 0.020, 0.0053, 0.008),
    "viral": (1.253, 0.038, 0.032, 0.008),
}
LIST_LEN = {"none": 0, "quiet": 3, "normal": 4, "viral": 10}

# Feature names, in the exact order the fitted ensemble expects them.
FEATURES = [
    "log_l3", "log_l1", "slope", "trend37", "ratio_w", "upfrac",
    "decay", "log_fav", "log_sess", "log_age", "is_new", "log_vis",
    "log_spike", "log_l7", "accel", "hotness", "headroom", "launch_lvl",
    "hist_cov", "cv7", "last_jump", "log_sum14", "w2_share",
    "sess_x_fav", "slope_x_fav", "proj_damp", "days_target",
    "level_vs_need", "hist_len", "slope3", "l3_vs_l7", "slope7",
]


def _logslope(seg):
    """Log-linear slope of daily visits over the non-zero days of seg."""
    xs = []
    ys = []
    for i, v in enumerate(seg):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    """The 32 features, in FEATURES order. Handles 7-day example records
    as well as the 14-day hidden ones."""
    d = g["daily_visits"]
    n = len(d)
    nz = [v for v in d if v > 0]
    nnz = len(nz)
    l1 = d[-1]
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / 7.0
    mid = sum(d[-7:-3]) / 4.0 if n >= 7 else l3
    w1 = sum(d[:7])
    w2 = sum(d[7:])
    med = statistics.median(nz) if nz else 0.0
    ups = 0
    tot = 0
    for a, b in zip(d, d[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b > a:
                ups += 1
    m = max(d) if d else 0
    imax = d.index(m) if d else 0
    after = d[imax + 1:]
    decay = (sum(after) / len(after)) / m if after and m > 0 else 1.0
    favr = g["favorites"] / max(1, g["visits"])
    lf = math.log(favr + 0.005)
    ls = math.log(max(0.1, g["avg_session_min"]))
    s_all = _logslope(d)
    s_7 = _logslope(d[-7:])
    s_3 = _logslope(d[-3:])
    need = max((TARGET - g["visits"]) / float(HORIZON_DAYS), 1.0)
    # Damped 30-day projection: cap daily growth and the level itself.
    s_cap = min(max(s_all, -0.05), 0.10)
    lvl = l3
    proj = float(g["visits"])
    for _ in range(HORIZON_DAYS):
        lvl = min(lvl * math.exp(s_cap), 3.0 * max(l3, 1.0))
        proj += lvl
    return [
        math.log(l3 + 1),                                  # log_l3
        math.log(l1 + 1),                                  # log_l1
        s_all,                                              # slope
        math.log((l3 + 1) / (mid + 1)),                    # trend37
        math.log((w2 + 1) / (w1 + 1)),                     # ratio_w
        ups / tot if tot else 0.0,                          # upfrac
        decay,                                              # decay
        lf,                                                 # log_fav
        ls,                                                 # log_sess
        math.log(g["days_since_release"]),                  # log_age
        1.0 if g["days_since_release"] <= 7 else 0.0,       # is_new
        math.log(g["visits"] + 1),                          # log_vis
        math.log((m + 1) / (med + 1)),                      # log_spike
        math.log(l7 + 1),                                   # log_l7
        s_7 - _logslope(d[:7]),                             # accel
        sum(d) / max(1, g["visits"]),                       # hotness
        math.log(l3 + 1) - math.log(need + 1),              # headroom
        math.log(nz[0] + 1) if nz else 0.0,                 # launch_lvl
        nnz / min(max(1, g["days_since_release"]), 14),     # hist_cov
        (statistics.pstdev(d[-7:]) / l7) if l7 > 0 else 0.0,  # cv7
        (d[-1] - d[-3]) / max(1.0, l3) if n >= 3 else 0.0,  # last_jump
        math.log(sum(d) + 1),                               # log_sum14
        sum(d[7:]) / max(1, sum(d)),                        # w2_share
        ls * lf,                                            # sess_x_fav
        s_all * lf,                                         # slope_x_fav
        math.log(max(1.0, proj) / 100000.0),                # proj_damp
        math.log(max(1.0, (TARGET - g["visits"]) / max(1.0, l3))),  # days_target
        math.log(max(0.01, l3 / need)),                     # level_vs_need
        float(nnz),                                         # hist_len
        s_3,                                                # slope3
        math.log((l3 + 1) / (l7 + 1)),                      # l3_vs_l7
        s_7,                                                # slope7
    ]


def week_stats(games):
    """(median second-half/first-half ratio, median growth slope)."""
    ratios = []
    slopes = []
    for g in games:
        d = g["daily_visits"]
        h = len(d) // 2
        w1 = sum(d[:h])
        w2 = sum(d[h:])
        if w1 > 0:
            ratios.append(w2 / w1)
        if g["visits"] < ELIGIBLE_MAX:
            slopes.append(_logslope(d))
    med_ratio = statistics.median(ratios) if ratios else 1.0
    med_slope = statistics.median(slopes) if slopes else 0.0
    return med_ratio, med_slope


def classify_week(med_ratio, med_slope):
    """Gaussian log-likelihood over the two platform-drift signals."""
    best = None
    for name, (mr, sr, ms, ss) in TYPE_PARAMS.items():
        ll = (-0.5 * ((med_ratio - mr) / sr) ** 2 - math.log(sr)
              - 0.5 * ((med_slope - ms) / ss) ** 2 - math.log(ss))
        if best is None or ll > best[0]:
            best = (ll, name)
    return best[1]


def _tree_value(tree, row):
    """Walk one tree. Node: [feat, threshold, left, right]; leaf: [value]."""
    node = tree
    while len(node) > 1:
        node = node[2] if row[node[0]] <= node[1] else node[3]
    return node[0]


def load_model():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def model_scores(rows, model):
    """Raw ensemble scores (log-odds); ranking by them == ranking by the
    breakout probability, so no sigmoid is needed."""
    init = model["init"]
    lr = model["lr"]
    trees = model["trees"]
    out = []
    for row in rows:
        total = init
        for tree in trees:
            total += lr * _tree_value(tree, row)
        out.append(total)
    return out


def rank_snapshot(snapshot, model):
    games = snapshot["games"]
    med_ratio, med_slope = week_stats(games)
    week = classify_week(med_ratio, med_slope)
    limit = LIST_LEN[week]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if limit == 0 or not eligible:
        return []
    rows = [game_features(g) for g in eligible]
    scores = model_scores(rows, model)
    order = sorted(range(len(eligible)),
                   key=lambda i: (-scores[i], eligible[i]["id"]))
    return [eligible[i]["id"] for i in order[:min(limit, len(eligible))]]


def process_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, model)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    model = load_model()
    if len(argv) >= 3:
        process_file(argv[1], argv[2], model)
        return 0
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        for fn in names:
            stem = fn[:-3]
            process_file(os.path.join(in_dir, fn),
                         os.path.join(out_dir, stem + ".out"), model)
        return 0
    # Fallback for local runs: snapshot on stdin, answer on stdout.
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot, model)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
