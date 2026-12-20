import hashlib
from gate import o, sha, np, json, Path
from importlib.metadata import version

cfg = json.loads((o / "config.json").read_text())
p = json.loads((o / "privacy.json").read_text())
T, B, k, b, N = map(cfg.get, ["T", "B", "k", "b", "N"])
beta, beta2 = cfg["adam"]["betas"]
eps = cfg["adam"]["eps"]
scale = p["multiplier"] * cfg["clip"] / B
pi = np.arange(T).reshape(k, b).T


def workload(beta):
    t = np.arange(1, T + 1)[:, None]
    return (
        np.tri(T) * (1 - beta) * beta ** np.maximum(t - t.T, 0) / (1 - beta**t)
    ).cumsum(0)


W = workload(beta)
versions = {
    x: version(x)
    for x in [
        "jax-privacy",
        "jax",
        "jaxlib",
        "torch",
        "numpy",
        "scipy",
        "opacus",
        "matplotlib",
    ]
}
meta = dict(
    versions=versions,
    config=cfg,
    participation=(pi + 1).tolist(),
    solver="dense.optimize fixed epoch orthogonal bands=None mean pg_tol=0.001 x64",
    workload=hashlib.sha256(W.tobytes()).hexdigest(),
    archive=json.loads((o / "stage1_acceptance.json").read_text())["hashes"],
    privacy_hash=sha(o / "privacy.json"),
    stream="torch CUDA float64 [8192 or remainder,T], seed=20261218+1000*r+block, rank=block%4",
    initial_m_v=0,
)
out = (
    Path("exp2")
    / hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
)
if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax_privacy.matrix_factorization import dense, sensitivity
    from scipy.linalg import solve_triangular
    from opacus.accountants import RDPAccountant

    assert versions["jax-privacy"] == "2.0.0"
    assert sha(o / "stage1_acceptance.json") == p["stage1"]
    for name in [
        "config.json",
        "G.npy",
        "indices.npy",
        "reference_training_metrics.csv",
    ]:
        assert sha(o / name) == meta["archive"][name]
    I = np.load(o / "indices.npy")
    assert (
        I.shape == (k, N)
        and (I == I[0]).all()
        and np.array_equal(np.sort(I[0]), np.arange(N))
    )
    rows = np.genfromtxt(
        o / "reference_training_metrics.csv", delimiter=",", names=True
    )
    assert k == 3 and T == b * k and np.array_equal(rows["step"], np.arange(1, T + 1))
    assert np.array_equal(rows["count"], np.tile([B] * (b - 1) + [N - B * (b - 1)], k))
    assert np.load(o / "G.npy", mmap_mode="r").shape == (
        T,
        sum(np.prod(s) for _, s in cfg["parameters"]),
    )
    np.testing.assert_allclose(W.sum(1), np.arange(1, T + 1), rtol=1e-13)
    assert np.array_equal(workload(0), np.tri(T))
    out.mkdir(exist_ok=True)
    print(out)
    a = RDPAccountant()
    a.step(noise_multiplier=p["multiplier"], sample_rate=1.0)
    epsilon = a.get_epsilon(delta=p["delta"])
    assert epsilon <= 3 and abs(epsilon - p["epsilon"]) < 1e-10
    trace = []

    def cb(info):
        trace.append(float(jnp.abs(info.grad).max()))
        if len(trace) % 25 == 0:
            print(len(trace), trace[-1])
        return dense.pg_tol_termination_fn(info)

    C = np.asarray(
        dense.optimize(
            n=T,
            epochs=k,
            A=jnp.asarray(W),
            bands=None,
            reduction_fn=jnp.mean,
            callback=cb,
        )
    )
    assert (
        trace[-1] <= 0.001
        and np.isfinite(C).all()
        and (C.diagonal() > 0).all()
        and not np.triu(C, 1).any()
    )
    X = (C.T @ C)[pi[:, :, None], pi[:, None, :]]
    # SDP primal Q=I; dual diagonal of absolute row sums dominates X by diagonal dominance.
    lo = np.trace(X, axis1=1, axis2=2)
    hi = abs(X).sum((1, 2))
    lib = float(sensitivity.fixed_epoch_sensitivity(jnp.asarray(C), k))
    assert (
        max(abs(lo - 1)) < 1e-10
        and max(hi - lo) < 1e-10
        and abs(lib**2 - max(hi)) < 1e-10
    )
    s = np.sqrt(max(hi))
    L = solve_triangular(C.T, W.T).T
    res = np.linalg.norm(L @ C - W) / np.linalg.norm(W)
    mf = s * s * np.sum(L**2)
    iid = k * np.sum(W**2)
    assert res < 1e-10 and mf < iid
    np.savez(out / "strategy.npz", W=W, C=C, L=L, pi=pi + 1, lower_sq=lo, upper_sq=hi)
    meta.update(
        grad_max=trace,
        cond=np.linalg.cond(C),
        residual=res,
        mf=mf,
        iid=iid,
        s_M=s,
        s_I=np.sqrt(k),
        library=lib,
        lower_sq=max(lo),
        upper_sq=max(hi),
        method="absolute Gram upper, SDP Q=I lower, squared tolerance 1e-10",
        epsilon=epsilon,
        delta=p["delta"],
        multiplier=p["multiplier"],
        accounting="zero-out RDP rate=1 steps=1",
        strategy_hash=sha(out / "strategy.npz"),
    )
    (out / "design.json").write_text(json.dumps(meta, indent=2))
    print(s, res, mf / iid)
