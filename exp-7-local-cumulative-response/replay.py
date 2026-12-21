import ctypes as ct
import hashlib, json, sys, time, subprocess
from pathlib import Path
import torch as t
import numpy as np
from tests.reference import validate

ds = [0.1, 0.01, 1e-4, 1e-6, 1e-8]
lib = ct.CDLL("./.tmp/exp7.so")


def apply(g, x, y, debug=False):
    T, N = g.shape
    assert T == 705 and all(
        a.is_contiguous() and a.dtype == t.double and a.shape == g.shape
        for a in (g, x, y)
    )
    p = t.tensor(
        [1 - b**i for b in (0.9, 0.999) for i in range(1, 706)] + ds,
        device=g.device,
        dtype=t.double,
    )
    o = g.new_empty((14, 4875 if debug else 2760, N))
    err = lib.launch(
        *(ct.c_void_p(a.data_ptr()) for a in (g, x, y, p, o)),
        N,
        int(debug),
        ct.c_void_p(t.cuda.current_stream().cuda_stream),
    )
    if err:
        raise RuntimeError(err)
    return o


def match(A, z, sm, fac):
    return t.linalg.solve_triangular(A, z.T, upper=False).contiguous() * sm * fac


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    errors = validate(apply, match)
    print(errors)
    if "--test" in sys.argv:
        sys.exit()
    root = Path("..")
    old = next(root.glob("exp-6*/fe54d262509740c0"))
    prior = json.loads((old / "manifest.json").read_text())
    cfg = prior["config"]
    Gfile = next(root.glob("exp-1*/outputs/G.npy"))
    Afile = next(root.glob("exp-2*/*/strategy.npz"))
    paths = [
        Gfile,
        Afile,
        Gfile.with_name("config.json"),
        old / "manifest.json",
        Path("kernel.cu"),
        Path("replay.py"),
        Path("tests/reference.py"),
    ]
    hashes = {p.name: sha(p) for p in paths}
    assert (
        hashes["G.npy"] == cfg["trajectory"]["G.npy"]
        and hashes["strategy.npz"] == cfg["strategy_sha256"]
    )
    assert hashes["config.json"] == cfg["trajectory"]["config.json"]
    seeds = cfg["seeds"]
    assert (
        len(set(seeds)) == len(seeds) == 100
        and cfg["betas"] == [0.9, 0.999]
        and cfg["eps_s2"] == 1e-8
    )
    G = np.load(Gfile, mmap_mode="r")
    A = np.load(Afile)["C"]
    assert G.shape == (705, 413572) and np.array_equal(A, np.tril(A)) and A[0, 0] > 0
    manifest = dict(
        hashes=hashes,
        seeds=seeds,
        delta=ds,
        starts=[1, 11, 51, 236, 471],
        betas=cfg["betas"],
        epsilon=1e-8,
        block=8192,
        batch=512,
        tail=192,
        shape=G.shape,
        scale_I=cfg["scale_I"],
        scale_M=cfg["scale_M"],
        bootstrap=20261221,
        torch=str(t.__version__),
        cuda=t.version.cuda,
        devices=[t.cuda.get_device_name(i) for i in range(4)],
        python=sys.version,
        numpy=np.__version__,
        command="bash run.sh",
        dtype="float64",
    )
    dest = Path(
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    )
    dest.mkdir(exist_ok=True)
    print(dest)
    Path(".tmp/current").write_text(str(dest))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    checks = dict(
        synthetic_max_abs=errors, atol=1e-12, rtol=1e-11, exp6_relative_tolerance=1e-11
    )

    def save():
        (dest / "checks.json").write_text(json.dumps(checks, indent=2))

    sm, si = cfg["scale_M"], cfg["scale_I"]
    L = np.linalg.solve(A, np.eye(705))
    h = np.linalg.norm(L, axis=1)
    a = si / (sm * h)
    checks["variance_relative"] = float(
        abs(((L * (sm * a / si)[:, None]) ** 2).sum(1) - 1).max()
    )
    save()
    assert checks["variance_relative"] < 1e-12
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
            totals = [m.new_zeros(14, 2760) for m in mats]
            for j, g in enumerate(blocks):
                rank = j % 4
                with t.cuda.device(rank):
                    z = t.randn(
                        g.T.shape,
                        device=g.device,
                        dtype=t.double,
                        generator=t.Generator(device=g.device).manual_seed(seed + j),
                    )
                    iid = z.T.contiguous() * si
                    mf = match(mats[rank], z, sm, fac[rank])
                    # A[0,0] > 0 implies the normalized first row is exactly e_1.
                    mf[0].copy_(iid[0])
                    Y = apply(g, mf, iid)
                    totals[rank] += Y.square_().sum(2)
                    del Y
            data = sum(v.cpu().numpy() for v in totals)
        assert data.shape == (14, 2760) and np.isfinite(data).all() and data.min() > 0
        target = np.load(old / path.name)[[6, 5, 3, 2, 10, 9, 15, 14, 20, 19, 25, 24]]
        err = float(abs(data[list(range(10)) + [12, 13], :705] / target - 1).max())
        checks["exp6_seed_max_relative"] = max(
            err, checks.get("exp6_seed_max_relative", 0)
        )
        checks["verified_seeds"] = r + 1
        save()
        print(r + 1, err, round(time.time() - start, 2))
        assert err < 1e-11
        if not path.exists():
            np.save(dest / "temp.npy", data)
            (dest / "temp.npy").replace(path)
