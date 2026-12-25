set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 python -u solver.py A C1 FH C0.98 D-1 B0.9 E0.9 >gpu0.log 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=1 python -u solver.py C0.99 F99 C0.9 D0 B0 B0.6 E0.99 >gpu1.log 2>&1 &
b=$!
CUDA_VISIBLE_DEVICES=2 python -u solver.py C0 C0.995 D-2 D2 B0.1 E0 E1 >gpu2.log 2>&1 &
c=$!
CUDA_VISIBLE_DEVICES=3 python -u solver.py FS D1 B0.3 B1 E0.98 E0.995 >gpu3.log 2>&1 &
d=$!
wait "$a";wait "$b";wait "$c";wait "$d"
