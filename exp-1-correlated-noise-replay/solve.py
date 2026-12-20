from gate import *

T, B, k = gate()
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
    if n < T:
        Z = np.random.default_rng(99).standard_normal((n, 200000))
        for d, c in zip(D, K):
            Y = d @ Z
            assert np.linalg.norm(Y @ Y.T / Z.shape[1] - c) < 0.02 * np.linalg.norm(c)
            assert (
                abs(np.mean(Y.cumsum(0) ** 2) / np.diag(A @ c @ A.T).mean() - 1) < 0.02
            )
    else:
        np.savez(o / "mf.npz", C=C, D=D, K=K)
        info.update(hash=sha(o / "mf.npz"), stage1=sha(o / "stage1_acceptance.json"))
        (o / "privacy.json").write_text(json.dumps(info, indent=2))


solve(12)
solve(T)
