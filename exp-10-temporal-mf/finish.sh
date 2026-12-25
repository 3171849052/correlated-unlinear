set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import pipeline as p,time
M=p.manifest()
choices=p.locked(M)['choices']
keys=set(M[n] for n in ['mf','iid',*choices.values()])
while any(not (p.out/f'test_{s}_{k}.json').exists() or p.result(k,s)['test'] is None for k in keys for s in p.cfg['test']):
 time.sleep(5)
PY
python report.py
python validate_results.py
