import torch as t, numpy as np, json, hashlib, time, resource, sys
from pathlib import Path

t.set_default_dtype(t.float64)
t.set_num_threads(3)
cfg = json.load(open("config.json"))


def digest(x):
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def init(n):
    global N, p, S, I, H, V, W, G, sig, amp, base, R, C0
    N = n
    p = n // 3
    d = np.load(f"base{n}.npz")
    sig = float(d["lam"]) * cfg["clip"] / 512
    C0 = t.tensor(d["C"])
    I = t.eye(n)
    S = I.cumsum(0)
    a = t.arange(n)

    def ema(b):
        h = b ** (a[:, None] - a).clamp_min(0) * S
        return h / h.sum(1, True)

    H, V = ema(0.9), ema(0.999)
    W = V.T @ V
    amp = t.tensor([0.1, 1.0, 10.0]) * sig * 3**0.5
    G = (
        t.stack([a * 0 + 1, t.linspace(1, 0, n), 1 - 2 * (a >= n // 2).double()], 1)[
            :, :, None
        ]
        * amp
    ).reshape(n, 9)
    base = effective(C0)[0]
    R = [loss(base, j, 16)[0].item() for j in range(6)]
    assert min(R) > 0


def sens(C):
    b = C.reshape(N, 3, p).permute(2, 0, 1)
    return (b.transpose(1, 2) @ b).abs().sum((1, 2)).sqrt()


def effective(C):
    s = sens(C).amax()
    return s * t.linalg.solve_triangular(C, I, upper=False), s


def strategy(x):
    C = x.tril(-1) + x.diag().exp().diag()
    # Reverse Gram-Schmidt preserves lower triangularity and positive diagonal
    a, b, c = C.chunk(3, 1)

    def remove(x, y):
        return x - y * ((x * y).sum(0) / y.square().sum(0))

    b = remove(b, c)
    a = remove(remove(a, c), b)
    C = t.cat([a, b, c], 1)
    return C / sens(C).repeat(3)


def u(y):
    return (H @ y) / ((V @ y.square()).sqrt() + 1e-8)


def loss(A, j, m):
    if j == 0:
        return (S @ A).square().sum(), {}
    if j == 1:
        return A.square().sum(), {}
    if j == 2:
        q = W * (A @ A.T).square()
        return q.sum(), dict(diag=q.trace(), off=q.sum() - q.trace())
    if j == 5:
        d = 1 / ((V @ (G.square() + sig**2 * A.square().sum(1, True))).sqrt() + 1e-8)
        b = (S @ (d * (H @ G) - u(G))).square().sum() / 9
        v = ((d.T[:, :, None] * (H @ A)).cumsum(1)).square().sum() * sig**2 / 9
        return b + v, dict(signal=b, perturb=v)
    rng = t.Generator().manual_seed(81 if m == 16 else 82)
    e = t.randn(N, m, generator=rng)
    z = sig * A @ t.cat([e, -e], 1)
    if j == 3:
        b = v = 0
        for g in G.split(3, 1):
            y = (g[:, :, None] + z[:, None]).flatten(1)
            err = (u(y).view(N, 3, -1) - u(g)[:, :, None]).cumsum(0)
            b = b + err.mean(2).square().sum() / 9
            v = v + err.var(2, unbiased=False).sum() / 9
        return b + v, dict(
            bias=b, center=v, zero=u(z).cumsum(0).square().sum() / z.size(1)
        )
    x = 1.0
    h = v = res = 0.0
    for i, r in enumerate(z.unbind(), 1):
        y = amp[:, None] * x + r
        h = 0.9 * h + 0.1 * y
        v = 0.999 * v + 0.001 * y.square()
        x = x - h / (1 - 0.9**i) / ((v / (1 - 0.999**i)).sqrt() + 1e-8) / N
        res = res + x.square().mean()
    return res / N, {}


def solve(j, w, budget):
    start = time.time()
    x = (C0.tril(-1) + C0.diag().log().diag()).requires_grad_()
    opt = t.optim.LBFGS(
        [x], max_iter=budget, line_search_fn="strong_wolfe", tolerance_change=1e-12
    )
    trace = []
    best = [float("inf"), None]

    def closure():
        opt.zero_grad()
        C = strategy(x)
        A, s = effective(C)
        f = (1 - w) * loss(A, 0, 16)[0] / R[0] + w * loss(A, j, 16)[0] / R[j]
        f.backward()
        trace.append([float(f.detach()), float(x.grad.abs().max())])
        if trace[-1][0] < best[0]:
            best[:] = [trace[-1][0], C.detach()]
        return f

    opt.step(closure)
    return best[1], dict(
        trace=trace,
        iterations=opt.state[x]["n_iter"],
        seconds=time.time() - start,
        rssKB=resource.getrusage(0).ru_maxrss,
        converged=trace[-1][1] <= 1e-7,
    )


def produce(name):
    start = time.time()
    if name == "iid":
        C = I
        info = {}
    elif name == "mf":
        C = C0
        info = dict(trace=np.load("base633.npz")["trace"].tolist())
    else:
        j, w = name.split("_")
        C, info = solve(int(j), float(w), int(Path("budget.txt").read_text()))
    A, s = effective(C)
    x = C.numpy()
    independent = max(np.abs(x[:, i::p].T @ x[:, i::p]).sum() for i in range(p)) ** 0.5
    res = float((A @ C / s - I).norm() / I.norm())
    assert (
        abs(independent - s) < 1e-9
        and res < 1e-8
        and (C.diag() > 0).all()
        and not A.triu(1).any()
    )
    key = digest(A)
    info.update(key=key, s=float(s), condition=float(t.linalg.cond(C)), residual=res)
    for j in range(6):
        f, aux = loss(A, j, 128)
        info["L" + str(j)] = float(f)
        info.update({k: float(v) for k, v in aux.items()})
    info["total"] = time.time() - start
    np.savez("out/" + key, C=C.numpy(), A=A.numpy(), s=float(s))
    Path("out/" + name + ".meta").write_text(json.dumps(info))
    print(name, key[:8], info["L0"], info["L1"], info["total"], flush=True)


names = ["iid", "mf", "4_1"] + [f"{j}_{w}" for j in (5, 3, 2, 1) for w in cfg["grid"]]
if __name__ == "__main__":
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(6, initializer=init, initargs=(633,)) as pool:
        pool.map(
            produce,
            [n for n in names if not Path("out/" + n + ".meta").exists()],
            chunksize=1,
        )
