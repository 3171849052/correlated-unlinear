set -eo pipefail
source env.sh
test "$(realpath "$(which python)")" = "$(realpath ../../envs/coul/bin/python)"
python -m pip install --no-deps --no-index jax_privacy-2.0.0-py3-none-any.whl
python -m pip freeze >coul_env.txt
diff -u train_env.txt coul_env.txt >env.diff || true
python -u response.py
python -u audit.py |tee audit.log
cp outputs/mf.npz outputs/pilot_mf.npz
cp outputs/privacy.json outputs/pilot_privacy.json
python -u solve.py |tee coul_solve.log
python -c 'import numpy as np; a,b=[np.load("outputs/"+name+"mf.npz") for name in ("pilot_","")];print("matrix max difference",abs(a["C"]-b["C"]).max());np.testing.assert_allclose(a["C"],b["C"],atol=1e-12,rtol=1e-12)'
bash parallel.sh 20
python summary.py 20 |tee final.log
python plot.py
bash aux.sh
