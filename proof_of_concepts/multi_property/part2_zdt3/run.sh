#!/bin/bash
# usage: PY=/path/to/python ./run.sh <arm> [repetitions] [seed]
#   arm:         random | ei_only | parego_fixed | parego_a05 | parego_a5 | mixed (configs/bc_<arm>.yaml)
#   repetitions: default 5
#   seed:        default 13 (overrides SEED: sets the pool and the initial points)
# Output: runs/s<seed>/<arm>/ and runs/s<seed>/<arm>.log
S=$(dirname "$(readlink -f "$0")"); C=$S/configs
A=$1; R=${2:-5}; SEED=${3:-13}
[ -f "$C/bc_$A.yaml" ] || { echo "usage: $0 <random|ei_only|parego_fixed|parego_a05|parego_a5|mixed> [reps] [seed]"; exit 1; }
PY=${PY:-python}
REPO=$(git -C "$S" rev-parse --show-toplevel)
OUT=$S/runs/s${SEED}; mkdir -p "$OUT"
BC=$OUT/bc_$A.yaml
sed -e "s|^experiment_name:.*|experiment_name: $OUT/$A|" \
    -e "s|^SEED:.*|SEED: $SEED|" "$C/bc_$A.yaml" > "$BC"
cd "$REPO" && "$PY" scripts/benchmark_functions.py -bc "$BC" -mc "$C/gpr.yaml" \
    -acqmodes "$C/acq.yaml" -tfc "$C/tfc.yaml" -r "$R" --rerun > "$OUT/$A.log" 2>&1 \
  || { echo "FAILED $A seed $SEED (see $OUT/$A.log)"; exit 1; }
# The runner needs an absolute experiment_name to write here; the kept copy gets the relative one.
sed -i "s|^experiment_name:.*|experiment_name: runs/s${SEED}/$A|" "$OUT/$A/config/benchmark_config.yaml"
