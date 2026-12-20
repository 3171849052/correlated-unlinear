#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/../exp-1-correlated-noise-replay"
source env.sh
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python -u exp2/design.py | tee exp2/solve.log
python -u exp2/run.py | tee exp2/replay.log
python -u exp2/verify.py | tee exp2/verify.log
python -u exp2/check_first.py | tee exp2/first.log
