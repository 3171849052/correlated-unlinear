from pathlib import Path
import numpy as np, hashlib, json

k, B = 3, 512
old = Path("../exp-1-correlated-noise-replay/outputs")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax_privacy.matrix_factorization import dense, sensitivity
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from scipy.linalg import solve_triangular

lam = get_noise_multiplier(
    target_epsilon=3,
    target_delta=1e-5,
    sample_rate=1.0,
    steps=1,
    accountant="rdp",
    epsilon_tolerance=1e-6,
)
a = RDPAccountant()
a.step(noise_multiplier=lam, sample_rate=1.0)
eps = a.get_epsilon(delta=1e-5)
assert eps <= 3


def solve(n):
    A = np.tri(n)
    trace = []

    def cb(info):
        trace.append(float(jnp.abs(info.grad).max()))
        if len(trace) % 25 == 0:
            print(n, len(trace), trace[-1])
        return dense.pg_tol_termination_fn(info)

    if n == 705:
        original = old / "mf.npz"
        assert sha(original) == json.loads((old / "privacy.json").read_text())["hash"]
        C = np.load(original)["C"]
        trace = [json.loads((old / "privacy.json").read_text())["grad_max"][-1]]
    else:
        C = np.array(
            dense.optimize(
                n=n,
                epochs=k,
                A=jnp.asarray(A),
                bands=None,
                reduction_fn=jnp.mean,
                callback=cb,
            )
        )
    assert (
        trace[-1] <= 0.001
        and np.isfinite(C).all()
        and np.allclose(C, np.tril(C))
        and np.all(C.diagonal() > 0)
    )
    H = solve_triangular(C, np.eye(n), lower=True)
    X = C.T @ C
    blocks = np.array([X[i :: n // k, i :: n // k] for i in range(n // k)])
    s = np.sqrt(abs(blocks).sum((1, 2)).max())
    # Feasible all-aligned unit vectors attain the bound up to roundoff.
    assert np.isclose(s**2, blocks.sum((1, 2)).max(), atol=1e-10, rtol=1e-10)
    assert np.isclose(s, float(sensitivity.fixed_epoch_sensitivity(jnp.asarray(C), k)))
    res = np.linalg.norm((A @ H) @ C - A) / np.linalg.norm(A)
    ratio = s * s * np.sum((A @ H) ** 2) / (k * np.sum(A * A))
    assert res < 1e-10 and ratio <= 1 + 1e-8
    D = lam / B * np.stack([np.eye(n) * np.sqrt(k), s * H])
    K = D @ D.transpose(0, 2, 1)
    info = dict(
        epsilon=eps,
        delta=1e-5,
        multiplier=lam,
        s_I=np.sqrt(k),
        s_M=s,
        cond=np.linalg.cond(C),
        residual=res,
        R_sgd=ratio,
        grad_max=trace,
        scale="zero-out, no amplification, fixed epoch absolute Gram bound",
    )
    print(n, ratio, s, res)
    if n == 705:
        np.testing.assert_allclose(D, np.load(original)["D"], atol=1e-12)
    p = Path(f"out/{n}.npz")
    np.savez(p, C=C, H=H)
    info.update(
        steps=n,
        interval=n // 3,
        hash=sha(p),
        noise="sigma * Cclip * sensitivity / actual_batch times Z or H@Z; STP scales after noise using past noisy state only",
        scope="single ideal Gaussian mechanism, fixed participation, excludes tuning and shared random streams",
    )
    return info


Path("out/privacy.json").write_text(
    json.dumps([solve(n) for n in (669, 705)], indent=2)
)
