import ctypes as ct, hashlib, json, subprocess, time
from pathlib import Path
import torch as t, numpy as np, pandas as pd

root = Path("..")
Gfile = next(root.glob("exp-1*/outputs/G.npy"))
Afile = next(root.glob("exp-2*/*/strategy.npz"))
six = next(root.glob("exp-3*/six/per_seed.csv"))
old = next(root.glob("exp-5*/v*/config.json")).parent
cfg = json.loads((old / "config.json").read_text())
ds = cfg["delta"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


lib = ct.CDLL("./.tmp/exp6.so")


def apply(g, x, y, debug=False):
    T, N = g.shape
    p = t.tensor(
        [1 - 0.9**i for i in range(1, T + 1)]
        + [1 - 0.999**i for i in range(1, T + 1)]
        + [0]
        + ds,
        device=g.device,
        dtype=t.double,
    )
    o = g.new_zeros((108 if debug else 27, T, N)) if debug else g.new_empty((27, T, N))
    assert all(a.is_contiguous() and a.dtype == t.double for a in (g, x, y))
    lib.launch(
        *(ct.c_void_p(a.data_ptr()) for a in (g, x, y, p, o)),
        T,
        N,
        int(debug),
        ct.c_void_p(t.cuda.current_stream().cuda_stream),
    )
    return o


def test():
    rng = np.random.default_rng(5)
    g, y = rng.normal(size=(2, 8, 9))
    L = np.eye(8) + np.tril(rng.normal(size=(8, 8)), -1)
    x = L @ y / np.linalg.norm(L, axis=1)[:, None]

    def calc(g, x, y):
        return (
            apply(*(t.tensor(a.copy(), device="cuda") for a in (g, x, y)), True)
            .cpu()
            .numpy()
        )

    out = calc(g, x, y)
    ref = np.zeros_like(out)
    for b, d in enumerate([None] + ds):
        start = 0 if not b else 2 + 5 * b
        for k in range(5 if b else 7):
            m = v = r = 0
            for i in range(8):
                D = 1 if not b else d + (np.sqrt(v / (1 - 0.999**i)) if i else 0)
                z = D * (y[i] if k in (1, 3, 6) else x[i])
                m = 0.9 * m + 0.1 * z
                u = g[i] + (D * y[i] if k in (3, 4) else z if k == 2 else 0)
                v = 0.999 * v + 0.001 * u**2
                r = r + m / (1 - 0.9 ** (i + 1)) / (
                    1 if k >= 5 else np.sqrt(v / (1 - 0.999 ** (i + 1))) + 1e-8
                )
                ref[start + k, i] = r
                if k < 5:
                    ref[27 + start + k :: 27, i] = [z, m, v]
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-12)
    same = calc(g, y, y)
    changed = calc(g, 2 * x, y)
    for j in [0, 7, 12, 17, 22]:
        for a, b in [(0, 1), (2, 3), (4, 3)]:
            np.testing.assert_array_equal(same[j + a], same[j + b])
            np.testing.assert_array_equal(out[j + b :: 27], changed[j + b :: 27])
    np.testing.assert_array_equal(same[5], same[6])
    np.testing.assert_allclose(
        (out**2).sum(2),
        sum(
            (calc(g[:, s], x[:, s], y[:, s]) ** 2).sum(2)
            for s in (slice(4), slice(4, None))
        ),
        rtol=1e-12,
    )
    return abs(out - ref).max()


if __name__ == "__main__":
    print("test", test())
    paths = [
        Gfile,
        Afile,
        six,
        old / "replay.npy",
        old / "config.json",
        Path("kernel.cu"),
        Path(__file__),
        Gfile.with_name("config.json"),
    ]
    hashes = {p.name: sha(p) for p in paths[:-1]}
    hashes["training"] = sha(paths[-1])
    assert list(hashes.values())[:3] == [
        cfg["trajectory"]["G.npy"],
        cfg["strategy_sha256"],
        cfg["six_sha256"],
    ]
    assert hashes["training"] == cfg["trajectory"]["config.json"]
    for line in (old / "SHA256SUMS").read_text().splitlines():
        h, name = line.split()
        if name in ("config.json", "replay.npy"):
            assert hashes[name] == h
    assert (
        cfg["betas"] == [0.9, 0.999]
        and cfg["eps_s2"] == 1e-8
        and ds == [0.1, 0.01, 0.0001, 1e-8]
    )
    seeds = cfg["seeds"]
    assert len(set(seeds)) == len(seeds) == 100
    G = np.load(Gfile, mmap_mode="r")
    A = np.load(Afile)["C"]
    assert G.shape == (705, 413572) and np.array_equal(A, np.tril(A)) and A[0, 0] > 0
    base = pd.read_csv(six, float_precision="round_trip").values.reshape(100, 705, 9)
    assert (base[:, :, 0] == np.array(seeds)[:, None]).all() and (
        base[:, :, 2] == np.arange(1, 706)
    ).all()
    prev = np.load(old / "replay.npy")
    target = np.concatenate(
        [base[:, :, [5, 7, 3]].transpose(0, 2, 1), prev[:, 1, :8]], 1
    )
    ids = [1, 3, 6] + [j + k for j in range(7, 27, 5) for k in (1, 3)]
    manifest = dict(
        config=cfg,
        hashes=hashes,
        torch=str(t.__version__),
        cuda=t.version.cuda,
        devices=[t.cuda.get_device_name(i) for i in range(4)],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
        bootstrap=20261221,
        shape=G.shape,
        tail=192,
        dtype="float32 -> float64",
    )
    dest = Path(
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    )
    dest.mkdir(exist_ok=True)
    print(dest)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    sm, si = cfg["scale_M"], cfg["scale_I"]
    L = np.linalg.solve(A, np.eye(705))
    h = np.linalg.norm(L, axis=1)
    assert h.min() > 0
    q = (sm * h / si) ** 2
    a = si / (sm * h)

    def corr(X):
        V = X @ X.T
        return V / np.sqrt(np.outer(V.diagonal(), V.diagonal()))

    ce = abs(corr(L) - corr(a[:, None] * L)).max()
    assert ce < 1e-12 and abs(q * a * a - 1).max() < 1e-12
    pd.DataFrame(
        dict(
            step=np.arange(1, 706),
            mf_var=(sm * h) ** 2,
            iid_var=si**2,
            h=h,
            a=a,
            raw=q,
            matched=q * a * a,
        )
    ).to_csv(dest / "variance.csv", index=False)
    print("variance", q.min(), np.median(q), q.max(), sum(q > 1), ce)
    mats = [t.tensor(A, device=f"cuda:{i}") for i in range(4)]
    fac = [t.tensor(a[:, None], device=m.device) for m in mats]
    blocks = [
        t.tensor(G[:, i : i + 8192].copy(), dtype=t.double, device=mats[j % 4].device)
        for j, i in enumerate(range(0, G.shape[1], 8192))
    ]
    start = time.time()
    for r, seed in enumerate(seeds):
        path = dest / f"{seed}.npy"
        if path.exists():
            data = np.load(path)
        else:
            totals = [m.new_zeros(27, 705) for m in mats]
            for j, g in enumerate(blocks):
                rank = j % 4
                with t.cuda.device(rank):
                    z = t.randn(
                        g.T.shape,
                        device=g.device,
                        dtype=t.double,
                        generator=t.Generator(device=g.device).manual_seed(seed + j),
                    )
                    raw = (
                        t.linalg.solve_triangular(
                            mats[rank], z.T, upper=False
                        ).contiguous()
                        * sm
                    )
                    iid = z.T.contiguous() * si
                    if r == j == 0:
                        t.testing.assert_close(
                            mats[0] @ raw, sm * z.T, atol=1e-12, rtol=1e-11
                        )
                    Y = apply(g, raw * fac[rank], iid)
                    if r < 2:
                        t.testing.assert_close(
                            Y[
                                [0, 2, 4, 5]
                                + [b + k for b in range(7, 27, 5) for k in (0, 2, 4)],
                                0,
                            ],
                            Y[
                                [1, 3, 3, 6]
                                + [b + k for b in range(7, 27, 5) for k in (1, 3, 3)],
                                0,
                            ],
                            rtol=1e-9,
                            atol=1e-12,
                        )
                    totals[rank] += Y.square_().sum(2)
                    del Y
            data = sum(v.cpu().numpy() for v in totals)
        err = abs(data[ids] / target[r] - 1).max()
        print(r + 1, err, round(time.time() - start, 2))
        assert np.isfinite(data).all() and data.min() > 0 and err < 1e-9
        if not path.exists():
            np.save(dest / "temp.npy", data)
            (dest / "temp.npy").replace(path)
