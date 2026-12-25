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
    np.savez(f"base{n}", C=C, trace=trace, lam=lam, eps=eps)


if __name__ == "__main__":
    solve(12)
    solve(633)
