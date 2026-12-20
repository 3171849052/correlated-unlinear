"""v1.3 paired MF and IID STP replay. Reuse the v1.2 FP64 kernel."""

from pathlib import Path
import hashlib, json, time
import numpy as np
import torch as t
import stp
from design import o, out, T, sha, k, scale, eps


def inputs():
    old, config, base = stp.inputs()
    config.update(
        version="1.3",
        scale_I=scale * np.sqrt(k),
        denominators="ratio of means, groups 2/1, 3/5, 4/6, 7/9, 8/10, same delta",
        kernel_sha256=config["implementation"],
        implementation=sha(Path(__file__)),
        layout="seed, [MF,IID], [clean/noisy for each delta in order, plain first moment], step",
    )
    dest = stp.root / (
        "v13_"
        + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    )
    return dest, config, base, old


def run():
    dest, config, base, old = inputs()
    print(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    stp.test()
    G = np.load(o / "G.npy", mmap_mode="r")
    C = np.load(out / "strategy.npz")["C"]
    mats = [t.tensor(C, device=f"cuda:{i}") for i in range(4)]
    pars = [stp.params(m.device, T) for m in mats]
    blocks = []
    for block, i in enumerate(range(0, G.shape[1], 8192)):
        g = t.tensor(
            G[:, i : i + 8192].copy(), device=mats[block % 4].device, dtype=t.double
        )
        blocks.append((g, stp.clean(g)))
    results = []
    start = time.time()
    for r, seed in enumerate(config["seeds"]):
        totals = [m.new_zeros(2, 9, T) for m in mats]
        for block, (g, c) in enumerate(blocks):
            rank = block % 4
            with t.cuda.device(rank):
                gen = t.Generator(device=g.device).manual_seed(seed + block)
                z = t.randn(g.T.shape, device=g.device, dtype=t.double, generator=gen)
                mf = (
                    t.linalg.solve_triangular(mats[rank], z.T, upper=False).contiguous()
                    * config["scale_M"]
                )
                iid = z.T.contiguous() * config["scale_I"]
                for h, x in enumerate((mf, iid)):
                    y = stp.apply(g, x, c, pars[rank])
                    if r == 0 and block == 0:
                        for j, d in enumerate(stp.grid):
                            noise = d * x[0]
                            for noisy in (0, 1):
                                q = g[0] + noise if noisy else g[0]
                                t.testing.assert_close(
                                    y[2 * j + noisy, 0],
                                    noise / (q.abs() + eps),
                                    rtol=1e-10,
                                    atol=1e-12,
                                )
                        for j in (1, 2):
                            alpha = (stp.grid[j] - stp.grid[-1]) / (
                                stp.grid[0] - stp.grid[-1]
                            )
                            t.testing.assert_close(
                                y[2 * j],
                                y[6] + alpha * (y[0] - y[6]),
                                rtol=1e-9,
                                atol=1e-10,
                            )
                    totals[rank][h] += y.square_().sum(2)
        a = sum(m.cpu().numpy() for m in totals)
        assert np.isfinite(a).all() and a.min() >= 0
        for h in (0, 1):
            np.testing.assert_allclose(a[h, 8], base[r, :, 4 - h], rtol=1e-11, atol=0)
            np.testing.assert_allclose(
                a[h, :8:2, 0],
                np.square(stp.grid) * base[r, 0, 6 - h],
                rtol=1e-11,
                atol=0,
            )
        results.append(a)
        if (r + 1) % 10 == 0 or r == 0:
            print(r + 1, round(time.time() - start, 2))
    data = np.array(results)
    for h in (0, 1):
        print(
            "group",
            2 - h,
            "max relative deviation",
            abs(data[:, h, 8] / base[:, :, 4 - h] - 1).max(),
        )
    if (old / "replay.npy").exists():
        np.testing.assert_allclose(
            data[:, 0], np.load(old / "replay.npy"), rtol=1e-12, atol=0
        )
        print("v1.2 MF replay matched")
    np.save(dest / "replay.npy", data)


if __name__ == "__main__":
    run()
