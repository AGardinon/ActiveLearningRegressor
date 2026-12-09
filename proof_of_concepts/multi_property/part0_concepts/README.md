# Part 0: how multi-property acquisition works (no campaigns)

What would the multi-property acquisition choose if the model were perfect? This part needs no runs.
It applies `activereg`'s own `scalarize()` and `WeightSampler` to the true values of the ZDT3 pool
used in part 2 (4 inputs, 2 objectives, negated; 50,000 LHS points, seed 13, the exact pool the
part 2 runner builds for that seed).

```bash
python build_notebook.py analysis.ipynb      # then execute it, about 15 s
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

The kernel needs botorch (the `benchmarks` extra), e.g. the `coacerv` environment.

## Results

**1. The pool front is the reachable target.** The pool's Pareto front has 61 points, spread over
the 5 segments of the true front as 2, 1, 4, 11 and 43 points (left to right). It reaches 0.79 of
the true front's hypervolume. A point is on the true front only when `x2 = x3 = x4 = 0`, which a
uniform design almost never samples; a larger pool barely helps (see the plan, §4). Part 2 scores
campaigns against each seed's pool front.

**2. One weight = one direction, read the right way round.** Augmented Chebyshev with `min` picks
the point where the ray `μ̃ ∝ (1/w1, 1/w2)` meets the front. **A larger weight on a property moves
the choice away from it**: `w = (0.8, 0.2)` favours y2. ParEGO does not care, because its Dirichlet is
symmetric, but a fixed `weights: [0.8, 0.2]` entry favours **y2**, not y1.

**3. Why `min` (C5).** For 199 weights from `w1 = 0.005` to `0.995`, the point each scalarization
ranks highest over the whole pool:

| Scalarization | Distinct points chosen | Segments reached (of 5) |
|---|---|---|
| Chebyshev `min` (`activereg`) | **19** | **5** |
| Chebyshev `max` (`min` replaced by `max`, not in the package) | 5 | 2, the two ends |
| Weighted sum | 12 | 3, the convex parts |

Between the extremes, Chebyshev `min` walks along the whole front. Below `w1` ≈ 0.05 and above
≈ 0.95, the `ρ` term (a plain weighted sum) takes over and the choice jumps to the end that favours
the property with the large weight.

**4. The Dirichlet α decides where on the front the weights point.** Share of 5,000 sampled
weights whose choice lies in each segment:

| | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| α = 0.5 | 0.28 | 0.12 | 0.12 | 0.25 | 0.23 |
| α = 1 | 0.18 | 0.17 | 0.18 | 0.31 | 0.16 |
| α = 5 | 0.02 | 0.18 | 0.42 | 0.37 | 0.01 |

α = 0.5 reaches both ends; α = 5 almost never does and concentrates on the middle segments. This
is why part 2 compares α = 0.5 with α = 5, and why the mixed protocol (per-property EI for the ends
+ ParEGO α = 5 for the middle) needs pure ParEGO at α = 0.5 as its control.

## What this does not show

The figures use the true values, normalised on the whole pool. In a campaign the means come from the
model, EI adds exploration through `σ_z`, and `y_min` / `y_max` come from the training set and change
every cycle, so the weight → point map shifts as the campaign learns. Parts 1 and 2 show how much
of this ideal picture survives.
