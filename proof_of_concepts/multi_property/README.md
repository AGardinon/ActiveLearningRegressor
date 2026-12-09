# Proof of concept: optimising several properties at once

`activereg` can run a campaign on two (or more) properties together, for example the size and the
uptake of a particle. Usually no single point is best for both, so the goal is the set of **best
trade-offs**: the points where one property cannot improve without the other getting worse (the
**Pareto front**). This folder shows, with runnable examples, how the method works and how well it
finds that set.

## How it works, in short

1. One model is trained for each property.
2. To choose a new point, the properties are combined into a single score using a **weight**
   (how much each property counts). The usual single-property acquisition (e.g. expected
   improvement) then runs on that score.
3. The weight is drawn at random, **a new one for every point** (this is ParEGO). Different weights
   point at different parts of the front, so over the campaign the whole front gets explored. If all
   points of a batch shared one weight, they would all aim at the same part of the front.

The random weights come from a Dirichlet distribution with a parameter α: α < 1 favours the two
ends of the front, α > 1 its middle.

## What is in the folder

| Part | What it shows | Runs needed |
|---|---|---|
| `part0_concepts/` | What the scoring would pick with a perfect model: one weight = one direction on the front; why the `min` form of the score is used; where α sends the weights | none |
| `part1_branincurrin/` | A real campaign step by step on a 2-input problem, where everything can be drawn | 45 campaigns, ~1 min |
| `part2_zdt3/` | Six strategies compared on a harder problem whose front is split into 5 separate pieces | 90 campaigns, ~10 min |

Each part has its own README (setup, how to run, full results) and a `build_notebook.py` that writes
the analysis notebook. The small result files of every run are kept in `runs/`, so the notebooks can be
built without re-running the campaigns.

## Main results

From part 2 (4 inputs, front in 5 pieces, 100 points per campaign, 15 campaigns per strategy).
"Front found" is the share of the best achievable front that the campaign recovers (its
hypervolume); "pieces" is how many of the 5 pieces it reaches.

| Strategy | Front found | Pieces (of 5) |
|---|---|---|
| Random weights, α = 0.5 | **0.90** | **4.2** |
| Per-property EI + random weights α = 5 (mixed) | 0.82 | 3.9 |
| Random weights, α = 5 | 0.81 | 3.5 |
| One fixed weight (0.5, 0.5) | 0.60 | 1.9 |
| Random points | 0.54 | 2.1 |
| Per-property EI only (no combined score) | 0.49 | 1.6 |

- **Random weights work; the alternatives do not.** Random points and per-property EI alone recover
  about half of the front.
- **A fixed weight finds only the piece it points at.** On a front with real trade-offs it is barely
  better than random points. (On the easier problem of part 1 it kept up.)
- **α matters.** With α = 5 the weights stay in the middle and the far end of the front is rarely
  reached; α = 0.5 reaches both ends.
- **Mixing per-property EI with random weights brings the ends back** when α is high, but it was not
  better than random weights with α = 0.5 alone, which already reach the ends.
- **The hardest piece is limited by the pool.** One piece of the front is represented by only 2–6 of
  the 50,000 candidate points; random weights with α = 0.5 reach it in 60% of the campaigns.

**In practice:** use random weights with α = 0.5. Use a fixed weight only if you want one specific
trade-off rather than the whole front.

## Two things to know

- **Fixed weights work the other way round.** With the current score, `weights: [0.8, 0.2]` favours
  the **second** property, not the first (part 0, section 2). This does not affect random weights.
  Documented in `scalarize()`; changing the formula is an open item.
- **A campaign can only reach points in its pool.** The measures above compare each campaign with the
  best trade-offs present in its pool, not with the true optimum of the function.

## How to run

The campaigns use `scripts/benchmark_functions.py` through each part's `run.sh`; the notebooks need
an environment with botorch (`pip install 'activereg[benchmarks]'`).

```bash
cd part2_zdt3
PY=/path/to/env/bin/python ./run.sh parego_a05 5 13    # one strategy, 5 repetitions, seed 13
python build_notebook.py analysis.ipynb                 # then execute the notebook
```

## Open items

- **Noise:** all tests are noise-free; lab measurements are not.
- **Batch size:** all tests use 4 points per cycle.
- **Sparse pools:** combine multi-property campaigns with adaptive pool refinement
  (`proof_of_concepts/pool_refinement/`), which only supports one property for its best-first rule.
- **Fixed-weight direction:** change the score to `min(y1/w1, y2/w2) + ρ·(y1 + y2)` so a larger weight
  means "more important"; this changes all random-weight runs, so these results would need re-running.
