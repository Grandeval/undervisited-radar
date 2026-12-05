# Undervisited Radar — Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Grandeval/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Grandeval/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one snapshot of Roblox game records and
ranks the games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days. Entry for the
[Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty on make.fun ($500, 15 paid places). Version 2 is smaller and
generalizes better than v1 (see Validation).

## Run

```sh
python3 main.py                      # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json     # single-case local run
```

Python 3.13, standard library only, no network, deterministic. About
0.08 s per snapshot (cap: 2 s).

## How it works

1. **32 features per game** from its 14 daily visit counts: recent level,
   persistent log-growth (slope over the non-zero days), recent momentum,
   spike shape, retention (favorites share, session length), age, headroom
   to the 100k target, and a damped 30-day projection (daily growth capped
   at 10%, level capped at 3x the recent level, so a 2-day launch cannot
   project to millions).
2. **Gradient-boosted trees** (80 depth-3 trees, logistic loss, fitted
   offline on the 12 public practice snapshots; stronger leaf
   regularization than v1: lambda 3, min-leaf 30) rank every eligible
   game by breakout chance. Weights: `weights.json` (2 decimals).
3. **Week-type detection from the platform itself.** The median
   second-half / first-half daily-visits ratio and the median growth
   slope separate the four week kinds (no-breakout ~0.88, quiet ~0.96,
   normal ~1.04, viral ~1.25). List length follows the week type — 0 /
   3 / 4 / 10 — because every wrong pick costs score and a list longer
   than the breakout count dilutes the correct picks.

## Validation (12 public practice snapshots, leave-one-week-out)

| | naive top-10 by last-day visits | naive top-10 by total visits | v2 | v1 |
|---|---|---|---|---|
| mean score | 0.064 | 0.046 | **0.684** | 0.646 |
| cases passed at 0.4 | 0 / 12 | 0 / 12 | **11 / 12** | 11 / 12 |

(v1's column is the same harness re-running the v1 hyperparameters, so
the comparison is apples-to-apples; v1's own report quoted 0.710 from
its different trainer.)

Per-case LOO scores (bar 0.4): quiet 0.00 / 0.47 / 0.70, normal 0.51 /
0.83 / 0.45, viral 0.79 / 0.77 / 0.68, no-breakout 1.00 / 1.00 / 1.00.
The one miss is a quiet week whose two breakouts show almost no signal
(a 3-day-old launch with declining visits, and a steady grower outranked
by new launches). Log-reg, week-type features, and single-feature rules
were tried and were worse (log-reg fails the public check, 76-84/100).

Shipped-artifact check (model fitted on all 12 weeks): ex1 = 1.0, all 13
public examples pass (dev 100/100, mean 0.861), confirmed by the kit's
own checker (grade-local, process driver), byte-identical outputs
across two runs, 0.05-0.09 s per case (cap 2 s). The entry reads its
input/output from /input and /output, or from MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR when the grader hands those over (process driver).
Compressed repo size is about half of v1's.

## Files

- `main.py` — the entrypoint (reads `/input`, writes `/output`)
- `weights.json` — fitted tree ensemble (80 trees, ~8 KB)
- `LICENSE` — MIT
- `.makefun/owner.json` — payout wallet claim file
