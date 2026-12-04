# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 paid places). Program: `main.py` (Python 3.13, standard library only),
fitted weights: `model.json` (a text data file).

## What it does

Reads one JSON snapshot per case from `$MAKEFUN_INPUT_DIR` (default `/input`,
files `<id>.in`) and writes `{"ranked": [...]}` per case to `$MAKEFUN_OUTPUT_DIR`
(default `/output`, files `<id>.out`): at most 10 eligible game ids
(`visits < 25,000`), likeliest breakout first; an empty list when nothing
clears the bar.

## The model

Gradient-boosted trees (80 trees, depth 3) predicting P(a game passes 100,000
visits within 30 days), fitted offline on the kit's 12 public practice
snapshots (2,325 eligible games, 68 breakouts) and evaluated here with a
pure-stdlib tree walk — the shipped probabilities reproduce the fitted model
bit-for-bit on all 13 public examples (max probability difference 0.0).

Features are archetype-aware, because the two kinds of games behave
differently:

- **New launches** (fewer than 14 active days) have leading zeros that would
  fake a huge log-slope; growth is measured over active days only.
- **Established games** (14 active days) are scored on their 14-day trend
  (last-3 vs first-3, log-slope) and current level.
- **Staying power** (favorites share, session length) separates launches that
  keep growing from one-day spikes that fade — the simulation's own hint.
- **Platform drift** (median log-slope of the whole snapshot) tells a viral
  week from a quiet week and from a week where nothing breaks out.

Picks are games with P >= 0.20, best first, at most 10. The bar is what makes
the no-breakout weeks pass: with nothing above it the answer is the empty
list, the only answer that scores on those weeks.

## Validation (blind, leave-one-snapshot-out on the 12 practice weeks)

Mean score **0.666**; 11/12 weeks at or above the 0.2 bar, 10/12 at or above
0.4, 9/12 at or above 0.6; all 3 no-breakout weeks answered with an empty
list. On the public examples as shipped (model trained on all 12): 13/13
pass, including the brief example (exactly `["g114"]`, score 1.0).

Runtime: ~0.27 s for all 13 public examples (2 s cap per case). Two runs are
byte-identical (no randomness, no clock, no network).
