"""Builds proof_of_concepts/multi_property/part2_zdt3/analysis.ipynb (cells below, in order).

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
# Part 2: comparing acquisition strategies on a disconnected front (ZDT3 4D)

ZDT3's Pareto front is split into **5 separate segments** (S1 to S5, left to right; part 0 shows them).
A strategy that covers the front has to find every segment, not only fill one.

**Questions**
- **C1:** does ParEGO find the pool's front better than random sampling and than per-property EI
  alone, at the same budget?
- **C2:** does it reach the segments the pool contains?
- **C3:** do random weights beat a fixed (0.5, 0.5) weight, and how does α change where the
  points land?
- **CX:** does the mixed protocol (EI on y1 + EI on y2 + ParEGO α=5) cover both the ends (from
  the EI points) and the middle (from ParEGO)? The control is pure ParEGO at α=0.5, which already
  reaches the ends (part 0, section 4).

**Setup** (see `README.md`; configs in `configs/`):
- ZDT3, 4 inputs, negated (both properties maximised); pool = 50,000 LHS points set by the seed;
- 4 random initial points, then 25 cycles × 4 points = 100 acquired points;
- GPR (`MATERN_W`, 50 restarts), StandardScaler, `highest_landscape` (percentile 90, fps);
- ParEGO: augmented Chebyshev, ρ = 0.05; seeds 13, 21, 42 × 5 repetitions per arm.

| Arm | Each cycle (4 points) |
|---|---|
| `random` | 4 random pool points |
| `ei_only` | EI on y1 × 2 + EI on y2 × 2 |
| `parego_fixed` | ParEGO, `weights: [0.5, 0.5]`: one direction, the 4 points spread by fps |
| `parego_a05` | q-ParEGO, a new Dirichlet(0.5) weight per point |
| `parego_a5` | q-ParEGO, a new Dirichlet(5) weight per point |
| `mixed` | EI on y1 × 1 + EI on y2 × 1 + q-ParEGO Dirichlet(5) × 2 |

**Measures**, always against **the seed's own pool front** (the best a pool-based campaign can
reach; part 0 shows it sits at ~80% of the true front's hypervolume), in quality space normalised
on the pool:
- **hypervolume** of the acquired points / hypervolume of the pool front;
- **segments reached**: a segment counts as reached when an acquired point lies within ε = 0.05
  of one of its pool-front points;
- **front coverage**: share of pool-front points with an acquired point within ε.

Only the small result files are kept in `runs/`; the pools are rebuilt here from the seed.
""")

code(r"""
import json
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

from activereg.data import DatasetGenerator
from activereg.benchmarkFunctions import FUNCTIONS_DICT
from activereg.metrics import compute_pareto_front, compute_hypervolume

RUNS = Path('runs')
SEEDS = [13, 21, 42]
XS, YS = ['x1', 'x2', 'x3', 'x4'], ['y1', 'y2']
N_INIT, N_ACQ = 4, 100
EPS = 0.05
HV_REF = np.array([-0.01, -0.01])

# Reference categorical palette, fixed order
ARMS = {
    'parego_a05':   dict(label='q-ParEGO α=0.5',      color='#257de0'),
    'parego_a5':    dict(label='q-ParEGO α=5',        color='#f47230'),
    'mixed':        dict(label='mixed (EI + ParEGO α=5)', color='#00b894'),
    'parego_fixed': dict(label='ParEGO fixed (0.5, 0.5)', color='#f2a600'),
    'ei_only':      dict(label='EI y1 + EI y2',       color='#ee7fac'),
    'random':       dict(label='random',              color='#008a17'),
}
SEG_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
POOL_GREY, FRONT_INK, TEXT_2, OFF = '#d9d8d4', '#3d3d3a', '#6b6a66', '#c3c2bd'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e4e0', 'grid.linewidth': 0.6,
                     'lines.linewidth': 2, 'font.size': 10, 'legend.frameon': False})

def read_cfg(seed, arm, name):
    with open(RUNS / f's{seed}' / arm / 'config' / name) as f:
        return yaml.safe_load(f)

# --- true front segments, from the botorch function itself (x1 on a grid, x2..x4 = 0)
tfc0 = read_cfg(SEEDS[0], 'parego_a05', 'target_function_config.yaml')
FD = FUNCTIONS_DICT[tfc0['function_parameters']['function']]
FP = FD['function_params']
xg = torch.zeros(20_001, FP['n_dimensions'], dtype=torch.double)
xg[:, 0] = torch.linspace(0, 1, 20_001, dtype=torch.double)
T = -FD['function_class'](dim=FP['n_dimensions'])(xg).numpy()
T = T[compute_pareto_front(T, maximize=True)]
T = T[np.argsort(T[:, 0])]
SEGMENTS = np.split(T, np.flatnonzero(np.diff(T[:, 0]) > 0.02) + 1)
assert len(SEGMENTS) == 5
SEG_NAMES = [f'S{i + 1}' for i in range(5)]
SEG_Y1 = np.array([[s[0, 0], s[-1, 0]] for s in SEGMENTS])

def segment_of(Yraw):
    # y1 = -x1 does not depend on the distance term, so the y1 interval decides the segment
    y1 = Yraw[:, 0][:, None]
    d = np.maximum(SEG_Y1[None, :, 0] - y1, 0) + np.maximum(y1 - SEG_Y1[None, :, 1], 0)
    return np.argmin(d, axis=1)

def make_pool(seed):
    tfc = read_cfg(seed, 'parego_a05', 'target_function_config.yaml')
    ts = dict(tfc['train_set_parameters'])
    gen = DatasetGenerator(n_dimensions=FP['n_dimensions'], bounds=FP['bounds'], negate=ts.pop('negate'), seed=seed)
    ts['val_size'] = None
    df = gen.generate_dataset(function=FD['function_class'], **ts)
    X, Y = df[XS].to_numpy(), df[YS].to_numpy()
    scaler = StandardScaler().fit(X)                       # data_scaler: StandardScaler, as in the runner
    lo, hi = Y.min(0), Y.max(0)
    pf = compute_pareto_front(Y, maximize=True)
    PFq = (Y[pf] - lo) / (hi - lo)
    return dict(Y=Y, lo=lo, hi=hi, pf=pf, PF=Y[pf], PFq=PFq, pf_seg=segment_of(Y[pf]),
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
for s in SEEDS:                                            # seed guard
    init = {a: DATA[(s, a)].query('cycle == 0').pool_idx.to_numpy() for a in ARMS}
    assert all((init[a] == init['random']).all() for a in ARMS), f'initial points differ across arms, seed {s}'
print('pools rebuilt, all logged points found; initial points identical across arms for every seed × rep')

display(pd.DataFrame(
    {f'seed {s}': list(np.bincount(POOLS[s]['pf_seg'], minlength=5)) + [len(POOLS[s]['PF'])] for s in SEEDS},
    index=SEG_NAMES + ['pool front, total']).rename_axis('pool-front points'))
""")

code(r"""
# --- per-run curves: hypervolume, segments reached, coverage, against the number of points
def run_curves(seed, Yraw):
    P = POOLS[seed]
    Yq = (Yraw - P['lo']) / (P['hi'] - P['lo'])
    D = np.linalg.norm(P['PFq'][:, None] - Yq[None], axis=2)      # (pool-front pts, run pts)
    hv, seg, cov = [], [], []
    for n in range(N_INIT, len(Yq) + 1):
        Yn = Yq[:n]
        hv.append(compute_hypervolume(Yn[compute_pareto_front(Yn)], HV_REF) / P['hv'])
        hit = D[:, :n].min(1) < EPS                               # pool-front points covered
        cov.append(hit.mean())
        seg.append(len(np.unique(P['pf_seg'][hit])))
    reached = np.zeros(5, bool)
    reached[np.unique(P['pf_seg'][D.min(1) < EPS])] = True
    return np.array(hv), np.array(seg), np.array(cov), reached

ROWS = []
for (s, a), tp in DATA.items():
    for r, g in tp.groupby('repetition'):
        hv, seg, cov, reached = run_curves(s, g[YS].to_numpy())
        ROWS.append(dict(arm=a, seed=s, rep=r, hv=hv, seg=seg, coverage=cov, reached=reached))
RES = pd.DataFrame(ROWS)
NPTS = np.arange(N_INIT, N_INIT + N_ACQ + 1)
print(f'{len(RES)} campaigns scored')
""")

md(r"""
## 1. What each strategy samples

Seed 13, repetition 1 of every arm, in the objective space. Grey: the pool; dark: its Pareto front;
large grey: the 4 initial points (the same in every arm). In the mixed panel the marker shows which
entry chose the point.
""")

code(r"""
SEED, REP = 13, 1
P = POOLS[SEED]
fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
for ax, (arm, st) in zip(axs.flat, ARMS.items()):
    r = DATA[(SEED, arm)].query('repetition == @REP')
    ax.scatter(*P['Y'][::10].T, s=2, c=POOL_GREY, lw=0, rasterized=True)
    ax.scatter(*P['PF'].T, s=10, c=FRONT_INK, lw=0, zorder=2)
    init, acq = r[r.cycle == 0], r[r.cycle > 0]
    ax.scatter(init.y1, init.y2, s=60, c='#9c9c9c', edgecolors='white', linewidths=0.8, zorder=3)
    if arm == 'mixed':
        for src, mk, lab in [('ei_y1', '>', 'EI y1'), ('ei_y2', '^', 'EI y2'), ('parego_a5', 'o', 'ParEGO α=5')]:
            q = acq[acq.acquisition_source == src]
            ax.scatter(q.y1, q.y2, s=42, marker=mk, c=st['color'], edgecolors='white', linewidths=0.6, zorder=4, label=lab)
        ax.legend(loc='lower left', fontsize=8)
    else:
        ax.scatter(acq.y1, acq.y2, s=34, c=st['color'], edgecolors='white', linewidths=0.6, zorder=4)
    row = RES.query('arm == @arm and seed == @SEED and rep == @REP').iloc[0]
    ax.set_title(f"{st['label']}\nHV {row['hv'][-1]:.2f}, segments {row['seg'][-1]}/5, coverage {row['coverage'][-1]:.2f}")
for ax in axs[1]: ax.set_xlabel('y1 (maximise)')
for ax in axs[:, 0]: ax.set_ylabel('y2 (maximise)')
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. How fast the front is found (C1)

All 15 campaigns per arm (3 seeds × 5 reps), against the number of points (the 4 initial ones
included). Lines are medians, bands the interquartile range.
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
for ax, (key, name, ylim) in zip(axs, [('hv', 'hypervolume / pool front', (0, 1.02)),
                                       ('seg', 'segments reached (of 5)', (0, 5.2)),
                                       ('coverage', 'front coverage', (0, 1.02))]):
    for arm, st in ARMS.items():
        M = np.stack(RES.query('arm == @arm')[key].to_numpy())
        q25, q50, q75 = np.percentile(M, [25, 50, 75], axis=0)
        ax.fill_between(NPTS, q25, q75, color=st['color'], alpha=0.13, lw=0)
        ax.plot(NPTS, q50, c=st['color'], label=st['label'], drawstyle='steps-post' if key == 'seg' else 'default')
    ax.set(xlabel='points (4 initial + acquired)', ylabel=name, ylim=ylim)
axs[0].legend(loc='lower right', fontsize=9)
plt.tight_layout(); plt.show()

summary = {}
for arm, st in ARMS.items():
    sub = RES.query('arm == @arm')
    for n in [54, 104]:
        i = n - N_INIT
        summary[(st['label'], f'HV @{n}')] = round(np.mean([h[i] for h in sub['hv']]), 2)
        summary[(st['label'], f'segments @{n}')] = round(np.mean([g[i] for g in sub['seg']]), 1)
        summary[(st['label'], f'coverage @{n}')] = round(np.mean([c[i] for c in sub['coverage']]), 2)
    summary[(st['label'], 'median HV @104')] = round(np.median([h[-1] for h in sub['hv']]), 2)
    summary[(st['label'], 'all 5 segments @104')] = f"{sum(g[-1] == 5 for g in sub['seg'])}/{len(sub)}"
cols = [f'{m} @{n}' for n in [54, 104] for m in ['HV', 'segments', 'coverage']] + ['median HV @104', 'all 5 segments @104']
print('means over 15 campaigns per arm, unless marked median')
display(pd.Series(summary).unstack()[cols])
""")

md(r"""
## 3. Which segments are reached (C2)

Share of the 15 campaigns per arm that reach each segment by the end (104 points). The number of
pool-front points per segment (table at the top) is a reminder that S1 and S2 are represented by only
a handful of pool points.
""")

code(r"""
reach = pd.DataFrame({ARMS[a]['label']: np.mean(np.stack(RES.query('arm == @a')['reached']), axis=0) for a in ARMS},
                     index=SEG_NAMES).T
display(reach.round(2))
""")

md(r"""
## 4. Where on the front the points land (C3, CX)

Every acquired point (initial points excluded) assigned to the segment of the nearest pool-front
point if it lies within ε of it, otherwise counted as **off the front**. Shares over all 15 campaigns
per arm. For the mixed arm, the second chart splits its points by the entry that chose them.
""")

code(r"""
def landing(seed, Yraw):
    P = POOLS[seed]
    Yq = (Yraw - P['lo']) / (P['hi'] - P['lo'])
    D = np.linalg.norm(Yq[:, None] - P['PFq'][None], axis=2)      # (points, pool-front pts)
    near = D.min(1) < EPS
    lab = np.full(len(Yq), 5)                                     # 5 = off the front
    lab[near] = P['pf_seg'][D[near].argmin(1)]
    return lab

def shares(frames):
    labs = np.concatenate([landing(s, f[YS].to_numpy()) for s, f in frames])
    return np.bincount(labs, minlength=6) / len(labs)

LAND = {ARMS[a]['label']: shares([(s, DATA[(s, a)].query('cycle > 0')) for s in SEEDS]) for a in ARMS}
MIXED = {name: shares([(s, DATA[(s, 'mixed')].query('cycle > 0 and acquisition_source == @src')) for s in SEEDS])
         for src, name in [('ei_y1', 'mixed: EI y1 points'), ('ei_y2', 'mixed: EI y2 points'),
                           ('parego_a5', 'mixed: ParEGO α=5 points')]}

def stacked(ax, table, title):
    names = list(table)[::-1]
    left = np.zeros(len(names))
    for k, (lab, col) in enumerate(zip(SEG_NAMES + ['off the front'], SEG_COLORS + [OFF])):
        vals = np.array([table[n][k] for n in names])
        ax.barh(names, vals, left=left, color=col, edgecolor='white', linewidth=2, label=lab)
        for y, (v, l) in enumerate(zip(vals, left)):
            if v >= 0.06:
                ax.text(l + v / 2, y, f'{v:.2f}', ha='center', va='center', fontsize=8, color='#1f1f1d')
        left += vals
    ax.set(xlim=(0, 1), xlabel='share of acquired points', title=title)
    ax.grid(axis='y', visible=False)

fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 7.5), gridspec_kw={'height_ratios': [6, 3]})
stacked(ax, LAND, 'Where each arm samples')
stacked(bx, MIXED, 'Mixed arm, by entry')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=6)
plt.tight_layout(); plt.show()
display(pd.DataFrame({**LAND, **MIXED}, index=SEG_NAMES + ['off the front']).T.round(2))
""")

md(r"""
## 5. The weights that were drawn

`w1` of every ParEGO point (all seeds and reps): the sampler does what part 0 assumed.
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bins = np.linspace(0, 1, 41)
for arm, src in [('parego_a05', 'parego_a05'), ('parego_a5', 'parego_a5'), ('mixed', 'parego_a5')]:
    w = np.concatenate([[json.loads(x)[0] for x in DATA[(s, arm)].query('acquisition_source == @src').resolved_weights]
                        for s in SEEDS])
    ax.hist(w, bins=bins, density=True, histtype='step', lw=2, color=ARMS[arm]['color'],
            label=f"{ARMS[arm]['label']} ({len(w)} points)")
ax.set(xlabel='w1', ylabel='density')
ax.legend(loc='upper center', fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
## What this shows

Numbers are over the 15 campaigns per arm, at the end of the budget (104 points), unless stated.

- **C1: ParEGO with random weights finds the front; the baselines do not.** Hypervolume 0.82–0.90
  of the pool front and 3.5–4.2 of 5 segments for the three random-weight arms, against 0.54 and
  2.1 for random sampling and 0.49 and 1.6 for per-property EI alone.
- **Per-property EI alone is the worst arm.** EI on y1 goes straight to the y1 end of the front
  (S5). EI on y2 chases high y2, which ZDT3 offers in several off-front humps of the pool; it mostly
  gets stuck there (in the mixed arm, 91% of the EI-y2 points are off the front). One end, nothing
  in between.
- **C2: q-ParEGO α=0.5 reaches S2–S5 in 80–100% of the campaigns and S1 in 60%** (4.2 of 5 segments
  on average; all 5 in 7 of 15). S1 is the limiting segment: it is represented by only 2–6 pool
  points, far above the bulk of the pool. Because S1's points have by far the highest y2, the
  hypervolume depends heavily on whether S1 is found: outcomes are bimodal, so medians and means differ.
- **C3: random weights are essential here, unlike on BraninCurrin.** The fixed (0.5, 0.5) weight
  reaches 0.60 hypervolume and 1.9 segments, barely above random sampling. It never reaches S1 or S2,
  and 83% of its points are off the front, clustered in one region. On a front split into separate
  segments, one direction finds at most the segment it points to.
- **α decides which segments are reached, as part 0 predicted.** α=0.5 beats α=5 (hypervolume 0.90
  against 0.81, segments 4.2 against 3.5). α=5 almost never reaches S1 (7% of campaigns); part 0's
  α map sends only 2% of α=5 weights to S1.
- **CX: adding per-property EI to ParEGO α=5 brings back the ends.** Against pure α=5, S1 is reached
  in 60% of the campaigns instead of 7%, and all 5 segments in 9 of 15 instead of 1. The EI-y1 points
  land on S5 (98%), the EI-y2 points occasionally on S1. The mixed arm therefore covers both ends and the
  middle.
- **But on this function, mixing is not better than pure ParEGO α=0.5**, which reaches the ends by
  itself. Segments are comparable (3.9 against 4.2; all 5 in 9 against 7 of 15, within the noise of
  15 campaigns); mean hypervolume (0.82 against 0.90) and coverage (0.80 against 0.89) are lower for
  the mixed arm, its median hypervolume higher (the S1 effect above). Most of its EI-y2 budget is
  spent off the front.

**Reading the shares in section 4:** 47–89% of points are "off the front" for every arm. That is
expected: ε = 0.05 is tight, and every arm spends points learning the landscape before it can sit on
the front.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, out)
print(f'wrote {out} ({len(cells)} cells)')
