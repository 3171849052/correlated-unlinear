#!/bin/bash
set -eo pipefail
mkdir -p .tmp
source env.sh
nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC kernel.cu -o .tmp/exp7.so
python -u replay.py | tee .tmp/run.log
D=$(cat .tmp/current)
cat .tmp/run.log >> "$D/run.log"
python summarize.py "$D"
python tests/archive.py "$D"
python plot.py "$D"
python report.py "$D"
