"""Builds proof_of_concepts/multi_property/part1_branincurrin/analysis.ipynb (cells below, in order).

usage: python build_notebook.py analysis.ipynb
then execute it after the runs (needs botorch: the `benchmarks` extra), e.g.
  jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
"""
import sys
import nbformat as nbf

out = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Part 1: a multi-property campaign, step by step (BraninCurrin 2D)

Part 0 showed what the scalarization would choose with a perfect model. Here a real campaign has to
learn the two properties from a handful of points. BraninCurrin has 2 inputs, so everything can be
drawn in the input space as well as in the objective space.

**This part is a walk-through, not a comparison.** On BraninCurrin every strategy, even per-property
EI alone, reaches ~98% of the pool front's hypervolume within ~30 points (checked on the earlier
`benchmarks/2D` runs). The comparisons are in part 2 (ZDT3).

**Setup** (see `README.md`; configs in `configs/`):
- BraninCurrin, negated (both properties maximised); pool = 5,000 LHS points set by the seed;
- 4 random initial points, then 10 cycles × 4 points = 40 acquired points;
- GPR (`MATERN_W`, 50 restarts), StandardScaler, `highest_landscape` (percentile 90, fps);
- seeds 13, 21, 42 × 5 repetitions per arm.

| Arm | Each cycle |
|---|---|
| `parego_a05` | q-ParEGO: 4 points, **a new Dirichlet(0.5) weight for each** |
| `parego_fixed` | ParEGO with `weights: [0.5, 0.5]`: one direction, the 4 points spread by fps |
| `random` | 4 random pool points |

Only the small result files are kept in `runs/` (`train_points_data.csv`, `benchmark_data.csv`,
`config/`). The pools are regenerated here from the seed, and the first cell checks that every
logged point is found in the regenerated pool.

### Contents
1. One campaign, cycle by cycle.
2. Inside one cycle: four weights, four landscapes, four points.
3. The three arms side by side.
""")

code(r"""
import json
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

from activereg.data import DatasetGenerator
from activereg.benchmarkFunctions import FUNCTIONS_DICT
from activereg.metrics import compute_pareto_front, compute_hypervolume
from activereg.experiment import setup_multi_property_ml_model, sampling_block

RUNS = Path('runs')
SEEDS = [13, 21, 42]
XS, YS = ['x1', 'x2'], ['y1', 'y2']
N_INIT = 4
COVER_EPS = 0.05          # a pool-front point counts as covered when an acquired point is this close (quality space)
HV_REF = np.array([-0.01, -0.01])

# Reference categorical palette, fixed order
ARMS = {
    'parego_a05':   dict(label='q-ParEGO, Dirichlet α=0.5', color='#257de0'),
    'parego_fixed': dict(label='ParEGO, fixed w=(0.5, 0.5)', color='#f47230'),
    'random':       dict(label='random', color='#00b894'),
}
POOL_GREY, FRONT_INK, TEXT_2, NEW = '#d9d8d4', '#3d3d3a', '#6b6a66', '#f47230'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e4e0', 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'font.size': 10, 'legend.frameon': False})

def read_cfg(seed, arm, name):
    with open(RUNS / f's{seed}' / arm / 'config' / name) as f:
        return yaml.safe_load(f)

def make_pool(seed):
    # The runner's pool for this seed, rebuilt from the run's own target-function config.
    tfc = read_cfg(seed, 'parego_a05', 'target_function_config.yaml')
    fd = FUNCTIONS_DICT[tfc['function_parameters']['function']]
    fp, ts = fd['function_params'], dict(tfc['train_set_parameters'])
    gen = DatasetGenerator(n_dimensions=fp['n_dimensions'], bounds=fp['bounds'],
                           negate=ts.pop('negate'), seed=seed)
    ts['val_size'] = None
    df = gen.generate_dataset(function=fd['function_class'], **ts)
    X, Y = df[XS].to_numpy(), df[YS].to_numpy()
    scaler = StandardScaler().fit(X)                      # data_scaler: StandardScaler, as in the runner
    lo, hi = Y.min(0), Y.max(0)
    pf = compute_pareto_front(Y, maximize=True)
    PFq = (Y[pf] - lo) / (hi - lo)
    return dict(X=X, Y=Y, Xs=scaler.transform(X), lo=lo, hi=hi, pf=pf, PFq=PFq,
                hv=compute_hypervolume(PFq, HV_REF), tree=cKDTree(scaler.transform(X)))

POOLS = {s: make_pool(s) for s in SEEDS}

def load_run(seed, arm):
    tp = pd.read_csv(RUNS / f's{seed}' / arm / 'train_points_data.csv')
    d, idx = POOLS[seed]['tree'].query(tp[XS].to_numpy())
    assert d.max() < 1e-8, f'{arm} s{seed}: a logged point is not in the regenerated pool'
    assert np.allclose(POOLS[seed]['Y'][idx], tp[YS].to_numpy(), rtol=1e-5, atol=1e-5)
    tp['pool_idx'] = idx
    return tp

DATA = {(s, a): load_run(s, a) for s in SEEDS for a in ARMS}

# Seed guard: within a seed, every arm starts each repetition from the same initial points.
for s in SEEDS:
    init = {a: DATA[(s, a)].query('cycle == 0').sort_values(['repetition']).pool_idx.to_numpy() for a in ARMS}
    assert all((init[a] == init['parego_a05']).all() for a in ARMS), f'initial points differ across arms, seed {s}'
print('pools rebuilt, all logged points found; initial points identical across arms for every seed × rep')
""")

md(r"""
## 1. One campaign, cycle by cycle

Seed 13, repetition 1, `parego_a05`. Grey: the pool. Dark line: the pool's Pareto front, the best a
pool-based campaign can reach. Orange: the points acquired in that cycle. Dark: everything acquired
before.
""")

code(r"""
def quality(seed, Yv):
    P = POOLS[seed]
    return (Yv - P['lo']) / (P['hi'] - P['lo'])

def hv_ratio(seed, Yv):
    Yq = quality(seed, Yv)
    return compute_hypervolume(Yq[compute_pareto_front(Yq)], HV_REF) / POOLS[seed]['hv']

def front_line(ax, seed):
    P = POOLS[seed]
    F = P['Y'][P['pf']]
    F = F[np.argsort(F[:, 0])]
    ax.scatter(*P['Y'][::4].T, s=2, c=POOL_GREY, lw=0, rasterized=True)
    ax.plot(F[:, 0], F[:, 1], c=FRONT_INK, lw=1.2, alpha=0.7)

SEED, REP, ARM = 13, 1, 'parego_a05'
run = DATA[(SEED, ARM)].query('repetition == @REP')
SHOW = [0, 1, 2, 5, 10]
fig, axs = plt.subplots(1, len(SHOW), figsize=(18, 3.8), sharex=True, sharey=True)
for ax, c in zip(axs, SHOW):
    front_line(ax, SEED)
    old, new = run[run.cycle < c], run[run.cycle == c]
    ax.scatter(old.y1, old.y2, s=26, c=FRONT_INK, edgecolors='white', linewidths=0.6, zorder=3)
    ax.scatter(new.y1, new.y2, s=60, c=NEW, edgecolors='white', linewidths=0.8, zorder=4)
    sofar = run[run.cycle <= c]
    ax.set_title(f'after cycle {c}: {len(sofar)} points\nHV = {hv_ratio(SEED, sofar[YS].to_numpy()):.2f} of the pool front')
    ax.set_xlabel('y1 (maximise)')
axs[0].set_ylabel('y2 (maximise)')
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. Inside one cycle: four weights, four landscapes, four points

In cycle 2 the campaign has 8 points. q-ParEGO draws **one weight per point**: each weight
gives its own scalarization, its own expected-improvement landscape and its own choice. Points already
chosen in the cycle are removed before the next weight is used.

To draw the landscapes, this cell **refits the GPR** on the 8 training points of the logged run and
calls `sampling_block` once per logged weight (as a fixed-weight entry with 1 point, on the candidates
left at that moment). This is the same code path the campaign used. The refit can land on slightly
different GP hyperparameters than the original run, because the optimizer restarts are random; the
table under the figure says whether each reproduced choice matches the logged one.

With a single fixed weight, all 4 points would come from **one** landscape and be spread only in the
input space (fps). This is why every point of the batch gets its own weight (C4).
""")

code(r"""
CYCLE = 2
P = POOLS[SEED]
acq_cfg = read_cfg(SEED, ARM, 'acquisition_mode_settings.yaml')['acquisition_parameters']
model_cfg = read_cfg(SEED, ARM, 'model_config.yaml')
base_entry = next(e for e in acq_cfg if e['name'] == ARM)

train = run[run.cycle < CYCLE]
picks = run[run.cycle == CYCLE]
weights = [np.array(json.loads(w)) for w in picks.resolved_weights]

np.random.seed(SEED)                      # makes this cell repeatable (GPR restarts use numpy's global RNG)
model = setup_multi_property_ml_model(model_cfg, YS)
model.train(P['Xs'][train.pool_idx], P['Y'][train.pool_idx])

available = np.ones(len(P['X']), dtype=bool)
available[train.pool_idx] = False
rows, panels = [], []
for k, (w, logged) in enumerate(zip(weights, picks.pool_idx)):
    entry = {key: v for key, v in base_entry.items() if key != 'weight_sampler'}
    entry.update(weights=list(w), n_points=1)
    cand = np.flatnonzero(available)
    sel, land, meta = sampling_block(
        X_candidates=P['Xs'][cand], X_train=P['Xs'][train.pool_idx], Y_train=P['Y'][train.pool_idx],
        ml_model=model, acquisition_params=[entry], batch_selection_method='highest_landscape',
        batch_selection_params={'percentile': 90}, penalization_params=None)
    chosen = cand[sel[0]]
    panels.append((w, cand, land[0], chosen, logged))
    rows.append({'point': k + 1, 'w1': round(w[0], 3), 'w2': round(w[1], 3),
                 'reproduced = logged': bool(chosen == logged)})
    available[logged] = False             # follow the logged campaign, as the real cycle did

fig, axs = plt.subplots(2, 4, figsize=(18, 8.2))
for k, (w, cand, land, chosen, logged) in enumerate(panels):
    ax, bx = axs[0, k], axs[1, k]
    sc = ax.scatter(*P['X'][cand].T, c=land, s=5, cmap='Blues', lw=0, rasterized=True)
    ax.scatter(*P['X'][train.pool_idx].T, s=30, c=FRONT_INK, edgecolors='white', linewidths=0.6, label='training points')
    ax.scatter(*P['X'][chosen], marker='*', s=260, c=NEW, edgecolors='white', linewidths=0.8, zorder=4, label='chosen')
    if chosen != logged:
        ax.scatter(*P['X'][logged], marker='X', s=120, c='#ec4647', zorder=4, label='logged (differs)')
    ax.set(title=f'point {k + 1}: w = ({w[0]:.2f}, {w[1]:.2f})', xlabel='x1', ylabel='x2' if k == 0 else None)
    front_line(bx, SEED)
    bx.scatter(*P['Y'][train.pool_idx].T, s=30, c=FRONT_INK, edgecolors='white', linewidths=0.6)
    bx.scatter(*P['Y'][chosen], marker='*', s=260, c=NEW, edgecolors='white', linewidths=0.8, zorder=4)
    bx.set(xlabel='y1 (maximise)', ylabel='y2 (maximise)' if k == 0 else None)
axs[0, 0].legend(loc='lower left', fontsize=8)
fig.suptitle(f'Cycle {CYCLE}, seed {SEED}, rep {REP}. Top: input space, coloured by the EI landscape of that '
             'weight (darker = higher, scaled per panel). Bottom: objective space.', y=0.995)
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).set_index('point'))
""")

md(r"""
## 3. The three arms side by side

**a.** Seed 13, repetition 1 of each arm in the objective space (grey: the 4 shared initial points).

**b.** Over all 15 campaigns per arm (3 seeds × 5 reps), against the number of points
(initial points included): hypervolume as a fraction of the pool front's, and **front coverage**,
the share of pool-front points that have an acquired point within 0.05 (in quality space, normalised
on the pool). Lines are medians, bands the interquartile range.
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
for ax, (arm, st) in zip(axs, ARMS.items()):
    r = DATA[(SEED, arm)].query('repetition == @REP')
    front_line(ax, SEED)
    init, acq = r[r.cycle == 0], r[r.cycle > 0]
    ax.scatter(init.y1, init.y2, s=40, c='#9c9c9c', edgecolors='white', linewidths=0.6, zorder=3)
    ax.scatter(acq.y1, acq.y2, s=34, c=st['color'], edgecolors='white', linewidths=0.6, zorder=4)
    ax.set(title=f"{st['label']}\nHV = {hv_ratio(SEED, r[YS].to_numpy()):.2f}, 44 points", xlabel='y1 (maximise)')
axs[0].set_ylabel('y2 (maximise)')
plt.tight_layout(); plt.show()

def curves(seed, arm):
    out = []
    for _, r in DATA[(seed, arm)].groupby('repetition'):
        Yq = quality(seed, r[YS].to_numpy())
        PFq = POOLS[seed]['PFq']
        hv, cov = [], []
        for n in range(N_INIT, len(Yq) + 1):
            Yn = Yq[:n]
            hv.append(compute_hypervolume(Yn[compute_pareto_front(Yn)], HV_REF) / POOLS[seed]['hv'])
            cov.append(np.mean(np.min(np.linalg.norm(PFq[:, None] - Yn[None], axis=2), axis=1) < COVER_EPS))
        out.append((hv, cov))
    return out

CURVES = {arm: [c for s in SEEDS for c in curves(s, arm)] for arm in ARMS}
npts = np.arange(N_INIT, N_INIT + 41)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
for j, (ax, name) in enumerate(zip(axs, ['hypervolume / pool front', 'front coverage'])):
    for arm, st in ARMS.items():
        M = np.array([c[j] for c in CURVES[arm]])
        q25, q50, q75 = np.percentile(M, [25, 50, 75], axis=0)
        ax.fill_between(npts, q25, q75, color=st['color'], alpha=0.15, lw=0)
        ax.plot(npts, q50, c=st['color'], label=st['label'])
    ax.set(xlabel='points (4 initial + acquired)', ylabel=name, ylim=(0, 1.02))
axs[1].legend(loc='upper left')
plt.tight_layout(); plt.show()

tab = {}
for arm, st in ARMS.items():
    M = np.array(CURVES[arm])                       # (runs, 2, n)
    for n in [12, 24, 44]:
        tab[(st['label'], f'HV @{n}')] = M[:, 0, n - N_INIT].mean()
        tab[(st['label'], f'coverage @{n}')] = M[:, 1, n - N_INIT].mean()
display(pd.Series(tab).unstack().round(2))
""")

md(r"""
## What this shows

- **The loop works as designed.** In the example campaign the front is found in the first
  cycles (hypervolume 0.95 of the pool front after 8 points) and then filled in.
- **Inside a cycle, each weight gives its own landscape and its own point** (section 2). The
  landscapes are only as different as the weights: the two weights that put almost all weight on
  y2, (0.08, 0.92) and (0.03, 0.97), give almost the same landscape and two neighbouring points.
  The refit reproduced all 4 logged choices.
- **Both ParEGO arms clearly beat random sampling**: hypervolume 0.98–0.99 against 0.82 at 44
  points, front coverage 0.55–0.65 against 0.35.
- **On this function a fixed weight is as good as random weights** for most of the budget.
  Hypervolume is the same from ~20 points; the fixed weight covers more of the front early (0.45
  against 0.37 at 24 points), q-ParEGO more at the end (0.65 against 0.55 at 44). The reason is
  the shape of the front: in quality space the pool front spans only μ̃1 ∈ [0.91, 1.00] (against
  μ̃2 ∈ [0.23–0.33, 1.00], seeds 13/21/42), a short strip where y1 is already near its best. There
  is little trade-off for different directions to explore, and expected improvement plus fps
  spreads even a single direction over it.

The value of random weights (C3) therefore cannot be judged on BraninCurrin. It is tested in part 2,
on ZDT3, whose front is split into 5 separate segments.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, out)
print(f'wrote {out} ({len(cells)} cells)')
