set -eu
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python - <<'PY'
import matrix as m
m.init(633)
for n in ['mf','iid','B1','C0.01']+m.groups['E']:m.produce(n,m.C0)
PY
CUDA_VISIBLE_DEVICES=0 python -u cuda_solve.py B0.8,B0.6 C0.03 D0.01 D0.2 >gpu0.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -u cuda_solve.py A0.01 C0.05 A0.05 D0.03 D0.1 >gpu1.log 2>&1 &
b=$!
CUDA_VISIBLE_DEVICES=2 python -u cuda_solve.py B1.2,B1.5,B2 C0.1 A0.2 >gpu2.log 2>&1 &
c=$!
CUDA_VISIBLE_DEVICES=3 python -u cuda_solve.py A0.03 C0.2 A0.1 D0.05 >gpu3.log 2>&1 &
d=$!
wait "$a"; wait "$b"; wait "$c"; wait "$d"
