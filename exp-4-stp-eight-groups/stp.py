from design import (
    T,
    b,
    beta,
    beta2,
    eps,
    scale,
    out,
    o,
    meta,
    sha,
    json,
    np,
    Path,
    hashlib,
)
from response import t, ema
import triton
import triton.language as tl
import csv, time

grid = [0.1, 0.01, 0.0001, 1e-8]
six = Path("exp2/six/per_seed.csv")
root = Path("exp2/results/stp_eps_sweep")


@triton.jit
def _stp(G, X, CLEAN, PARAM, CORR, Y, D, N: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.program_id(1)
    valid = col < D
    delta = tl.load(PARAM + j // 2)
    b1 = tl.load(PARAM + 5)
    b2 = tl.load(PARAM + 6)
    e = tl.load(PARAM + 7)
    m = tl.full((BLOCK,), 0.0, tl.float64)
    v = tl.full((BLOCK,), 0.0, tl.float64)
    last = tl.full((BLOCK,), 0.0, tl.float64)
    p = tl.full((BLOCK,), 0.0, tl.float64)
    for i in range(N):
        offset = i * D + col
        x = tl.load(X + offset, valid, 0.0)
        z = x * (last + delta)
        if j == 8:
            z = x
            denom = tl.full((BLOCK,), 1.0, tl.float64)
        else:
            if j % 2 == 1:
                a = tl.load(G + offset, valid, 0.0) + z
                v = b2 * v + (1.0 - b2) * (a * a)
                last = tl.sqrt(v / tl.load(CORR + N + i))
            else:
                last = tl.load(CLEAN + offset, valid, 0.0)
            denom = last + e
        m = b1 * m + (1.0 - b1) * z
        p = p + (m / tl.load(CORR + i)) / denom
        tl.store(Y + j * N * D + offset, p, valid)


def params(device, n):
    par = t.tensor([*grid, 0.0, beta, beta2, eps], device=device, dtype=t.double)
    corr = t.tensor(
        [[1.0 - a**i for i in range(1, n + 1)] for a in (beta, beta2)],
        device=device,
        dtype=t.double,
    )
    return par, corr


def apply(g, x, c, par):
    n, d = g.shape
    assert g.is_contiguous() and c.is_contiguous() and x.is_contiguous()
    y = g.new_empty((9, n, d))
    _stp[(triton.cdiv(d, 128), 9)](g, x, c, *par, y, d, n, 128)
    return y


def clean(g):
    return ema(g.T.square(), beta2).sqrt().T.contiguous()


def test():
    n = 19
    t.manual_seed(11)
    g, x = t.randn((2, n, 273), dtype=t.double, device="cuda") * 0.003
    g[:, 0] = 0
    par = params(g.device, n)

    def calc(a, z):
        return apply(a, z, clean(a), par)

    y = calc(g, x)
    split = t.cat(
        [
            calc(a.contiguous(), z.contiguous())
            for a, z in zip(g.chunk(3, 1), x.chunk(3, 1))
        ],
        2,
    )
    t.testing.assert_close(y, split, rtol=1e-12, atol=1e-13)
    for j in range(8):
        delta = grid[j // 2]
        m = v = p = 0
        last = t.zeros_like(g[0])
        for i, (a, r) in enumerate(zip(g, x), 1):
            z = r / (1 / (last + delta))
            q = a + z if j % 2 else a
            v = beta2 * v + (1 - beta2) * q.square()
            last = (v / (1 - beta2**i)).sqrt()
            m = beta * m + (1 - beta) * z
            p = p + (m / (1 - beta**i)) / (last + eps)
            if i == 1:
                t.testing.assert_close(z, delta * r)
                t.testing.assert_close(
                    last.square(), (a + delta * r if j % 2 else a).square()
                )
                t.testing.assert_close(
                    y[j, 0], delta * r / (q.abs() + eps), rtol=1e-11, atol=1e-12
                )
            t.testing.assert_close(y[j, i - 1], p, rtol=1e-10, atol=1e-11)
    for j in (1, 2):
        t.testing.assert_close(
            y[2 * j],
            y[6] + (y[0] - y[6]) * ((grid[j] - grid[3]) / (grid[0] - grid[3])),
            rtol=1e-11,
            atol=1e-11,
        )
    t.testing.assert_close(y[0, 0].square().sum(), 100 * y[2, 0].square().sum())
    print("small tensor tests passed")


def inputs():
    design = json.loads((out / "design.json").read_text())
    for key, value in meta.items():
        assert design[key] == value, key
    for f in ("G.npy", "indices.npy", "config.json"):
        assert sha(o / f) == design["archive"][f]
    assert sha(out / "strategy.npz") == design["strategy_hash"]
    assert sha(six) == next(
        line.split()[0]
        for line in (six.parent / "SHA256SUMS").read_text().splitlines()
        if line.endswith(" per_seed.csv")
    )
    assert (
        six.read_text().splitlines()[0]
        == "seed,epoch,step,iid_m,mf_m,iid_clean_v,mf_clean_v,iid_noisy_v,mf_noisy_v"
    )
    base = np.loadtxt(six, delimiter=",", skiprows=1).reshape(-1, T, 9)
    seeds = base[:, 0, 0].astype(int)
    assert len(seeds) == 100 and np.array_equal(
        seeds, 20261218 + 1000 * np.arange(len(seeds))
    )
    assert (
        (base[:, :, 0] == seeds[:, None]).all()
        and (base[:, :, 1] == np.arange(T) // b + 1).all()
        and (base[:, :, 2] == np.arange(1, T + 1)).all()
    )
    assert np.isfinite(base).all() and (base[:, :, 3:] >= 0).all()
    assert (beta, beta2, eps) == (0.9, 0.999, 1e-8)
    assert (
        design["multiplier"] == scale * design["config"]["B"] / design["config"]["clip"]
    )
    config = dict(
        archive=str(out),
        design_sha256=sha(out / "design.json"),
        trajectory=design["archive"],
        strategy_sha256=design["strategy_hash"],
        six_sha256=sha(six),
        seeds=seeds.tolist(),
        stream=design["stream"],
        scale_M=scale * design["s_M"],
        delta=grid,
        primary=grid[-1],
        eps_s2=eps,
        betas=[beta, beta2],
        initial=dict(m=0, v=0, vhat=0, p=0),
        dtype="float64",
        steps=T,
        epoch_ends=list(range(b, T + 1, b)),
        versions=design["versions"],
        triton=triton.__version__,
        implementation=sha(Path(__file__)),
        lr_omitted=True,
        denominators="ordinary IID, ratio of means",
    )
    dest = (
        root
        / hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    )
    return dest, config, base


def replay():
    dest, config, base = inputs()
    dest.mkdir(parents=True, exist_ok=True)
    print(dest)
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    G = np.load(o / "G.npy", mmap_mode="r")
    C = np.load(out / "strategy.npz")["C"]
    matrices = [t.tensor(C, device=f"cuda:{i}") for i in range(4)]
    pars = [params(m.device, T) for m in matrices]
    blocks = []
    for block, i in enumerate(range(0, G.shape[1], 8192)):
        g = t.tensor(
            G[:, i : i + 8192].copy(), device=matrices[block % 4].device, dtype=t.double
        )
        blocks.append((g, clean(g)))
    results = []
    start = time.time()
    for r, seed in enumerate(config["seeds"]):
        sums = [m.new_zeros((9, T)) for m in matrices]
        for block, (g, c) in enumerate(blocks):
            rank = block % 4
            with t.cuda.device(rank):
                gen = t.Generator(device=g.device).manual_seed(seed + block)
                z = t.randn(g.T.shape, device=g.device, dtype=t.double, generator=gen)
                x = t.linalg.solve_triangular(matrices[rank], z.T, upper=False)
                x = x.contiguous() * config["scale_M"]
                y = apply(g, x, c, pars[rank])
                sums[rank] += y.square_().sum(2)
        a = sum(m.cpu().numpy() for m in sums)
        assert np.isfinite(a).all() and a.min() >= 0
        np.testing.assert_allclose(a[8], base[r, :, 4], rtol=1e-11, atol=0)
        np.testing.assert_allclose(
            a[:8:2, 0], np.square(grid) * base[r, 0, 6], rtol=1e-11
        )
        results.append(a)
        if (r + 1) % 10 == 0 or r == 0:
            print(r + 1, round(time.time() - start, 2), "seconds")
            np.save(dest / "replay.npy", np.array(results))
    print(
        "max group 2 relative error",
        abs(np.array(results)[:, 8] / base[:, :, 4] - 1).max(),
    )


if __name__ == "__main__":
    test()
    replay()
