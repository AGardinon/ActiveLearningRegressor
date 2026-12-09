"""Builds proof_of_concepts/multi_property/part0_concepts/analysis.ipynb (cells below, in order).

usage: python build_notebook.py analysis.ipynb
then execute it (needs botorch: the `benchmarks` extra), e.g.
  jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
"""
import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Part 0: how multi-property acquisition works in `activereg`

No model and no campaign here, just the ZDT3 pool used in part 2 and the scalarization code. The
figures show what the acquisition would choose **if the model were perfect** (predicted mean = true
value, σ = 0). Parts 1 and 2 show what happens when the model has to learn.

### Multi-property acquisition in four lines

1. **One model per property.** `setup_multi_property_ml_model` builds an independent model (here GPR)
   for every target; `predict` returns `(N, P)` arrays.
2. **A joint acquisition entry** (`target_variables: [y1, y2]`, `scalarization`, and `weight_sampler`
   or `weights`) turns the per-property `(μ, σ)` into a single `(μ_z, σ_z)` with `scalarize()`.
3. **Everything after that is single-property code, unchanged**: the acquisition function (EI, UCB, …)
   runs on `(μ_z, σ_z)`, and batch selection runs on the resulting 1-D landscape.
4. **ParEGO** = augmented Chebyshev scalarization + a **new random weight for every acquired point**
   (a batch of `q` points draws `q` weights).

**Convention:** every property is **maximised**. Properties are normalised to *quality space*,
`μ̃ = (μ − y_min) / (y_max − y_min)`, so 1 = best, 0 = worst.

### Contents

1. What the pool offers: its Pareto front against the true one.
2. The geometry of the Chebyshev scalarization: one weight = one direction.
3. Why `min` (finding C5): Chebyshev `min` against `max` and the weighted sum.
4. Where random weights land: the Dirichlet α (bridge to C3 and CX in part 2).

**Setup:** ZDT3, 4 inputs, 2 objectives, negated; 50,000 LHS points, seed 13. This is the same pool
the part 2 runner builds for seed 13 (checked: `DatasetGenerator` gives the runner's pool exactly).
""")

code(r"""
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from activereg.data import DatasetGenerator
from activereg.benchmarkFunctions import FUNCTIONS_DICT
from activereg.metrics import compute_pareto_front, compute_hypervolume
from activereg.acquisition import scalarize, WeightSampler

FUNCTION = 'ZDT3_2obj_4D'
POOL_SEED = 13
N_POOL = 50_000
RHO = 0.05                    # augmented Chebyshev rho, as in the part 2 configs
HV_REF = np.array([-1.0, -1.0])
XS, YS = ['x1', 'x2', 'x3', 'x4'], ['y1', 'y2']

# Reference categorical palette, fixed order (segments S1..S5, left to right on the front)
SEG_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
METHOD_COLORS = {'Chebyshev min': '#257de0', 'Chebyshev max': '#f47230', 'weighted sum': '#00b894'}
ORDINAL_BLUES = ['#84b9f3', '#257de0', '#0f4a96']    # light -> dark, for ordered values
POOL_GREY, FRONT_INK, TEXT_2 = '#d9d8d4', '#3d3d3a', '#6b6a66'

plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e4e0', 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'font.size': 10, 'legend.frameon': False})

# --- the pool, exactly as scripts/benchmark_functions.py builds it
fd = FUNCTIONS_DICT[FUNCTION]
fp = fd['function_params']
gen = DatasetGenerator(n_dimensions=fp['n_dimensions'], bounds=fp['bounds'], negate=True, seed=POOL_SEED)
pool = gen.generate_dataset(function=fd['function_class'], method='lhs', n_samples=N_POOL,
                            noise_std=0.0, val_size=None)
X, Y = pool[XS].to_numpy(), pool[YS].to_numpy()
pf_mask = compute_pareto_front(Y, maximize=True)
PF = Y[pf_mask]

# --- the true front, from the botorch function itself: x1 on a fine grid, x2..x4 = 0 (g = 1)
f = fd['function_class'](dim=fp['n_dimensions'])
xg = torch.zeros(20_001, fp['n_dimensions'], dtype=torch.double)
xg[:, 0] = torch.linspace(0, 1, 20_001, dtype=torch.double)
T = -f(xg).numpy()                                   # negated, as the pool
T = T[compute_pareto_front(T, maximize=True)]
T = T[np.argsort(T[:, 0])]
# segments = runs of the true front separated by gaps in y1
cuts = np.flatnonzero(np.diff(T[:, 0]) > 0.02) + 1
SEGMENTS = np.split(T, cuts)
N_SEG = len(SEGMENTS)
assert N_SEG == 5, f'expected the 5 ZDT3 segments, found {N_SEG}'
SEG_NAMES = [f'S{i+1}' for i in range(N_SEG)]

SEG_Y1 = np.array([[s[0, 0], s[-1, 0]] for s in SEGMENTS])   # y1 interval of each segment

def segment_of(points):
    # Segment whose y1 interval is nearest. On ZDT3, y1 = -x1 does not depend on the distance
    # term g, so y1 alone says which segment a point belongs to, even below the true front.
    y1 = points[:, 0][:, None]
    d = np.maximum(SEG_Y1[None, :, 0] - y1, 0) + np.maximum(y1 - SEG_Y1[None, :, 1], 0)
    return np.argmin(d, axis=1)

pf_seg = segment_of(PF)

# --- quality space, normalised on the pool (a campaign uses the training set instead, see the end)
Y_MIN, Y_MAX = Y.min(0), Y.max(0)
to_quality = lambda A: (A - Y_MIN) / (Y_MAX - Y_MIN)
print(f'pool: {len(Y)} points, pool Pareto front: {pf_mask.sum()} points, true-front segments: {N_SEG}')
""")

md(r"""
## 1. What the pool offers

The campaign can only acquire points that exist in the pool, so the **pool's own Pareto front** is
the best any pool-based campaign can reach. On ZDT3 a point lies on the true front only when
`x2 = x3 = x4 = 0` (the function's distance term `g` is then 1). A uniform design almost never puts
all three near 0 at once, so the pool front sits a little below the true one. Making the pool larger
barely helps (100k: +2–3 percentage points of hypervolume, 200k: +4; see `docs/multi_property/POC_PLAN.md` §4).

Part 2 therefore measures every campaign **against its seed's pool front**. The gap shown here
(pool front against true front) is a property of the pool, not of the acquisition.
""")

code(r"""
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'width_ratios': [1.5, 1]})

ax.scatter(Y[::10, 0], Y[::10, 1], s=2, c=POOL_GREY, lw=0, label='pool (1 in 10 shown)', rasterized=True)
for i, s in enumerate(SEGMENTS):
    ax.plot(s[:, 0], s[:, 1], c=SEG_COLORS[i], lw=2)
    ax.annotate(SEG_NAMES[i], s[np.argmax(s[:, 1])], xytext=(0, 8), textcoords='offset points',
                ha='center', color=TEXT_2, fontweight='bold')
ax.scatter(PF[:, 0], PF[:, 1], s=22, c=FRONT_INK, edgecolors='white', linewidths=0.8, zorder=3,
           label=f'pool Pareto front ({len(PF)} points)')
ax.plot([], [], c=TEXT_2, label='true Pareto front (coloured by segment)')
ax.set(xlabel='y1 (maximise)', ylabel='y2 (maximise)', title='a. ZDT3 pool, seed 13: objective space')
ax.legend(loc='upper right')

dist = X[:, 1:].sum(1)               # x2 + x3 + x4: 0 on the true front
bins = np.linspace(0, 3, 61)
bx.hist(dist, bins=bins, density=True, color='#257de0', alpha=0.55, label='whole pool')
bx.hist(dist[pf_mask], bins=bins, density=True, color='#f47230', alpha=0.85, label='pool Pareto front')
bx.set(xlabel='x2 + x3 + x4  (0 = on the true front)', ylabel='density',
       title='b. why the pool front sits below the true one')
bx.legend()
plt.tight_layout(); plt.show()

hv_pool = compute_hypervolume(PF[(PF > HV_REF).all(1)], HV_REF)
hv_true = compute_hypervolume(T[(T > HV_REF).all(1)], HV_REF)
tab = pd.DataFrame({
    'segment': SEG_NAMES,
    'true front, y1 range': [f'{s[0, 0]:.3f} to {s[-1, 0]:.3f}' for s in SEGMENTS],
    'pool front points': np.bincount(pf_seg, minlength=N_SEG),
}).set_index('segment')
display(tab)
print(f'hypervolume (ref {tuple(HV_REF)}): pool front / true front = {hv_pool / hv_true:.3f}')
""")

md(r"""
## 2. One weight = one direction

With weights `w = (w1, w2)` the augmented Chebyshev score of a point is

$$z = \min_i (w_i\,\tilde\mu_i) + \rho \sum_i w_i\,\tilde\mu_i ,\qquad \rho = 0.05 .$$

The `min` term only grows when the **weaker weighted property** grows. Its contours are L-shaped, with
the corner on the ray `μ̃ ∝ (1/w1, 1/w2)`. The best point is where the highest L still touches the
front: roughly where that ray crosses the front. A weight therefore picks a direction, and the
direction picks a point on the front. The small `ρ` term tilts the L slightly and breaks ties in
favour of overall quality; the dashed L-contours below are drawn with `ρ = 0` for clarity, while
the circled points use the real `scalarize()` with `ρ = 0.05`.

**Read the weights the right way round.** The ray is `1/w`, so a **larger weight on a property moves
the choice away from it**. A large `w1` stops property 1 from being the limiting one, and the score
is then decided by property 2. Two candidates in quality space, A = (0.9, 0.3) and B = (0.3, 0.9):

| `w` | z(A) | z(B) | chosen |
|---|---|---|---|
| (0.8, 0.2) | 0.099 | 0.201 | **B**, good on y2 |
| (0.2, 0.8) | 0.201 | 0.099 | **A**, good on y1 |

For ParEGO this does not matter: the Dirichlet is symmetric, so every direction is drawn equally
often. It matters for a **fixed** `weights:` entry: `weights: [0.8, 0.2]` favours **y2**, not y1.
""")

code(r"""
PFq = to_quality(PF)
zeros_pf = np.zeros_like(PF)

def chebyshev_min(Yv, w):
    # the package's own scalarize(), sigma = 0 (perfect model)
    mu_z, _ = scalarize(Yv, np.zeros_like(Yv), np.asarray(w, float), Y_MIN, Y_MAX,
                        method='augmented_chebyshev', rho=RHO)
    return mu_z

fig, ax = plt.subplots(figsize=(6.4, 6.0))
ax.scatter(*to_quality(Y[::10]).T, s=2, c=POOL_GREY, lw=0, rasterized=True)
ax.scatter(*PFq.T, s=18, c=FRONT_INK, edgecolors='white', linewidths=0.6, zorder=3, label='pool Pareto front')
for c, w in zip(ORDINAL_BLUES, [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2)]):
    w = np.array(w)
    k = np.argmax(chebyshev_min(PF, w))
    p = PFq[k]
    d = (1 / w) / np.linalg.norm(1 / w)                       # ray direction
    ax.plot([0, 1.25 * d[0]], [0, 1.25 * d[1]], c=c, lw=1.5, label=f'w = ({w[0]:.1f}, {w[1]:.1f}): ray, L-contour, choice')
    lvl = np.min(w * p)                                        # L-contour through the chosen point (rho = 0)
    cx, cy = lvl / w[0], lvl / w[1]
    ax.plot([cx, cx, 1.1], [1.1, cy, cy], c=c, lw=1.2, ls='--')
    ax.scatter(*p, s=140, facecolors='none', edgecolors=c, linewidths=2.2, zorder=4)
ax.scatter([1], [1], marker='*', s=160, c=FRONT_INK, zorder=4, label='ideal (1, 1)')
ax.set(xlim=(0, 1.1), ylim=(0, 1.1), aspect='equal', xlabel='μ̃1 (quality, 1 = best)',
       ylabel='μ̃2 (quality, 1 = best)',
       title='Chebyshev min: each weight picks a direction\n(a larger w_i points AWAY from property i)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1)
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Why `min` (finding C5)

Sweep 199 weights from `w1 = 0.005` to `0.995` and record the pool point each scalarization ranks
highest, over the **whole pool** (not only its front):

- **Chebyshev `min`**: `activereg`'s `scalarize(method='augmented_chebyshev')`.
- **Chebyshev `max`**: `max_i(w_i μ̃_i) + ρ Σ w_i μ̃_i`, written out in this cell. It is **not** in
  the package; it is the formula you get by replacing `min` with `max` (the error CLAUDE.md warns
  about).
- **Weighted sum**: `scalarize(method='weighted_sum')`.

A scalarization is useful for ParEGO only if different weights lead to different points spread
along the whole front. If they don't, random weights cannot cover the front.
""")

code(r"""
W1 = np.linspace(0.005, 0.995, 199)
Yq = to_quality(Y)

def pick(method, w):
    w = np.asarray(w, float)
    if method == 'Chebyshev min':
        return int(np.argmax(chebyshev_min(Y, w)))
    if method == 'Chebyshev max':                              # NOT in the package: for comparison only
        wt = w * Yq
        return int(np.argmax(wt.max(1) + RHO * wt.sum(1)))
    if method == 'weighted sum':
        mu_z, _ = scalarize(Y, np.zeros_like(Y), w, Y_MIN, Y_MAX, method='weighted_sum')
        return int(np.argmax(mu_z))

picks = {m: np.array([pick(m, (w1, 1 - w1)) for w1 in W1]) for m in METHOD_COLORS}

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
rows = []
for ax, (m, idx) in zip(axs, picks.items()):
    u = np.unique(idx)
    on_front = pf_mask[u]
    segs = np.unique(segment_of(Y[u][on_front])) if on_front.any() else []
    rows.append({'scalarization': m, 'distinct points chosen': len(u),
                 'of which on the pool front': int(on_front.sum()),
                 'segments reached (of 5)': len(segs)})
    ax.scatter(Y[::10, 0], Y[::10, 1], s=2, c=POOL_GREY, lw=0, rasterized=True)
    ax.scatter(PF[:, 0], PF[:, 1], s=14, c=FRONT_INK, lw=0, zorder=3)
    ax.scatter(Y[u, 0], Y[u, 1], s=110, facecolors='none', edgecolors=METHOD_COLORS[m], linewidths=2, zorder=4)
    ax.set(title=f'{m}: {len(u)} points, {len(segs)} of 5 segments', xlabel='y1 (maximise)')
axs[0].set_ylabel('y2 (maximise)')
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).set_index('scalarization'))
""")

md(r"""
The same sweep as a **weight → front** map: for each `w1`, the `y1` of the chosen point.

- **Chebyshev `min`**, in the middle of the range, walks along the whole front, through every
  segment. It walks *backwards* (larger `w1` → smaller `y1`), as explained in section 2.
- At the two extremes (here `w1` below ~0.05 or above ~0.95) the smallest weighted property is so
  small that the `ρ` term, a plain weighted sum, decides. The choice then jumps to the opposite
  end of the front: the end that favours the property with the **large** weight. Random weights still
  reach both ends, but partly through these jumps.
- **`max`** has a single switch at `w1 = 0.5`, between the two ends.
- The **weighted sum** skips the parts of the front that are not on its convex hull.
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for m, idx in picks.items():
    ax.step(W1, Y[idx, 0], where='mid', c=METHOD_COLORS[m], lw=2, label=m)
for i, s in enumerate(SEGMENTS):
    ax.axhspan(s[0, 0], s[-1, 0], color=SEG_COLORS[i], alpha=0.12, lw=0)
    ax.text(1.005, s[:, 0].mean(), SEG_NAMES[i], color=TEXT_2, va='center', fontweight='bold',
            transform=ax.get_yaxis_transform())
ax.set(xlabel='w1  (w2 = 1 − w1)', ylabel='y1 of the chosen point',
       title='Weight → chosen point (bands = true-front segments)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Where random weights land: the Dirichlet α

ParEGO draws each weight from `Dirichlet(α, α)` (`WeightSampler`). With two properties this is a
distribution of `w1` on [0, 1]:

- **α < 1** pushes weights toward the corners (0, 1) and (1, 0), i.e. the **ends** of the front
  (through both the backwards walk and the `ρ` jumps of section 3: either way, both ends);
- **α = 1** is uniform;
- **α > 1** concentrates them around (0.5, 0.5), i.e. the **middle** of the front.

Below, 5,000 weights per α are drawn with the package's `WeightSampler` and sent through the
Chebyshev `min` map of section 3. The argmax is taken over the pool front only. That is exact: with
`ρ > 0` and positive weights, a dominated point can never score highest, and the cell checks it on
a subset against the whole pool.

This is the reason for the α arms of part 2 (C3), and for the control of the mixed protocol (CX):
α = 0.5 alone already reaches the ends.
""")

code(r"""
ALPHAS = [0.5, 1.0, 5.0]
N_W = 5_000
rng = np.random.default_rng(0)
draws = {a: np.array([WeightSampler('dirichlet', n_properties=2, alpha=a).sample(rng) for _ in range(N_W)])
         for a in ALPHAS}

def front_pick(Wm):
    # argmax of Chebyshev min over the pool front, for many weights at once
    return np.array([np.argmax(chebyshev_min(PF, w)) for w in Wm])

# exactness check on a subset: pool-front argmax == whole-pool argmax
chk = draws[1.0][:40]
assert all(np.flatnonzero(pf_mask)[front_pick(chk)] == [np.argmax(chebyshev_min(Y, w)) for w in chk])

seg_share = {a: np.bincount(pf_seg[front_pick(W)], minlength=N_SEG) / N_W for a, W in draws.items()}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.4))
bins = np.linspace(0, 1, 41)
for c, a in zip(ORDINAL_BLUES, ALPHAS):
    ax.hist(draws[a][:, 0], bins=bins, density=True, histtype='step', color=c, lw=2, label=f'α = {a:g}')
ax.set(xlabel='w1', ylabel='density', title='a. sampled weights')
ax.legend(loc='upper center')

width = 0.26
xs = np.arange(N_SEG)
for j, (c, a) in enumerate(zip(ORDINAL_BLUES, ALPHAS)):
    ax_bars = bx.bar(xs + (j - 1) * width, seg_share[a], width=width - 0.02, color=c, label=f'α = {a:g}')
bx.set_xticks(xs, [f'{n}\n({k} pool pts)' for n, k in zip(SEG_NAMES, np.bincount(pf_seg, minlength=N_SEG))])
bx.set(ylabel='share of weights', title='b. segment of the point each weight selects')
bx.legend(loc='upper right')
plt.tight_layout(); plt.show()

display(pd.DataFrame(seg_share, index=SEG_NAMES).rename(columns=lambda a: f'α = {a:g}').round(3))
""")

md(r"""
## What this does not show

Everything above uses the **true** values, normalised on the **whole pool**. In a campaign:

- `μ` comes from the model, which is wrong early on, and EI on `(μ_z, σ_z)` adds exploration through
  `σ_z`;
- `y_min` and `y_max` come from the **training set** and change every cycle, so the
  weight → point map of sections 3–4 shifts as the campaign learns;
- the campaign can only move to points the model ranks highly, so a segment it has never sampled
  near can stay invisible.

Parts 1 and 2 show how much of this ideal picture survives.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, out)
print(f'wrote {out} ({len(cells)} cells)')
