# Undervisited Radar — Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Grandeval/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Grandeval/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster that reads one snapshot of Roblox game records and
ranks the games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days. Entry for the
[Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty on make.fun ($500, 15 paid places).

## Run

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # single-case local run
```

Python 3.13, standard library only, no network, deterministic. About 0.08 s
per snapshot (cap: 2 s).

## How it works

1. **32 features per game** from its 14 daily visit counts: recent level
   (last-day / last-3-day mean), persistent log-growth (slope over the
   non-zero days), recent momentum, spike shape (max vs median, decay
   after the peak), retention (favorites share, session length), age,
   headroom to the 100k target, and a damped 30-day projection (daily
   growth capped at 10%, level capped at 3x the recent level, so a
   2-day launch cannot project to millions). A one-day spike that fades
   scores low; a steady climb with strong retention scores high.
2. **Gradient-boosted trees** (120 depth-3 trees, logistic loss, fitted
   offline on the 12 public practice snapshots) rank every eligible game
   by breakout chance. Weights: `weights.json`.
3. **Week-type detection from the platform itself.** The median
   second-half / first-half daily-visits ratio and the median growth
   slope separate the four week kinds cleanly in the practice data
   (no-breakout ≈ 0.88, quiet ≈ 0.96, normal ≈ 1.04, viral ≈ 1.25).
   The list length follows the week type — empty for a no-breakout week,
   3 for quiet, 4 for normal, 10 for viral — because every wrong pick
   costs score and a list longer than the breakout count dilutes the
   correct picks.

## Validation (12 public practice snapshots, leave-one-week-out)

| | naive top-10 by last-day visits | naive top-10 by total visits | this program |
|---|---|---|---|
| mean score | 0.064 | 0.046 | **0.710** |
| cases passed at 0.4 | 0 / 12 | 0 / 12 | **11 / 12** |

Per-case scores (bar 0.4): quiet 0.00 / 0.70 / 0.53, normal 0.55 / 0.83 /
0.59, viral 0.79 / 0.77 / 0.75, no-breakout 1.00 / 1.00 / 1.00. The one
miss is a quiet week whose two breakouts show almost no signal in the
snapshot (one is a 3-day-old launch with declining daily visits, the
other a steady grower outranked by new launches) — games that are flat
at the snapshot and only start rising afterwards cannot be predicted
from any snapshot, and this program accepts those as misses rather than
chasing them.

Shipped-artifact check (model fitted on all 12 weeks, so in-sample for
the practice weeks — the held-out figures above are the honest estimate
for hidden weeks): the program scores ex1 = 1.0 and passes all 13
public examples locally (mean 0.921), confirmed by the kit's own
checker, with byte-identical outputs across two runs and 0.05–0.09 s
per case on the largest snapshot (cap 2 s).

## Files

- `main.py` — the entrypoint (reads `/input`, writes `/output`)
- `weights.json` — fitted tree ensemble (120 trees, ~20 KB)
- `LICENSE` — MIT
- `.makefun/owner.json` — payout wallet claim file
