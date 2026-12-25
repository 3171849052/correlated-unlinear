import torch as t, numpy as np, json, hashlib, time, resource, sys
from pathlib import Path

t.set_default_dtype(t.float64)
t.set_num_threads(1)
cfg = json.load(open("config.json"))


def digest(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()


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


out = Path("out")


def linear(a):
    return a.cumsum(0).square().sum()


def prec(a):
    return 1 / (sig * (V @ a.square().sum(1)).sqrt() + 1e-8)


def samples(m):
    e = t.randn(N, m, generator=t.Generator().manual_seed(81 if m == 16 else 82))
    return t.cat([e, -e], 1).to(I.device)


def response(a, m=16):
    z = (sig * a) @ samples(m)
    y = (G[:, :, None] + z[:, None, :]).reshape(N, -1)
    return u(y).cumsum(0).reshape(N, 9, -1), u(G).cumsum(0)[:, :, None]


def fit(y, h):
    den = y.square().mean()
    assert den > 0 and h.square().mean() > 0
    return (y * h).mean().clamp_min(0) / den


def objective(a, j):
    if j == "A":
        return sig**2 * linear(prec(a)[:, None] * (H @ a))
    if j == "B":
        return linear(a)
    if j == "C":
        r = a.square().sum(1)
        return (r / r.mean() - 1).square().mean()
    y, h = response(a)
    return (fit(y, h) * y - h).square().mean() / h.square().mean()


def frac(alpha):
    v = [1.0]
    for i in range(1, N):
        v.append(v[-1] * (i - 1 - alpha) / i)
    a = t.tensor(v)[t.arange(N)[:, None] - t.arange(N)] * S
    return t.linalg.solve_triangular(a, I, upper=False), a


def params(c):
    return c.tril(-1) + c.diag().log().diag()


def opt(name, prev):
    j = name[0]
    w = float(name[1:])
    eq = j == "B"
    ref = float(objective(base, j))
    target = float(base.square().sum() * w if eq else linear(base) * (1 + w))

    def con(a):
        return (a.square().sum() if eq else linear(a)) / target - 1

    x = params(prev).requires_grad_()

    def calc(x):
        a = effective(strategy(x))[0]
        return objective(a, j) / ref, con(a)

    def residual(x):
        f, g = calc(x)
        df = t.autograd.grad(f, x, retain_graph=True)[0]
        dg = t.autograd.grad(g, x)[0]
        mu = -(df * dg).sum() / dg.square().sum()
        if not eq:
            mu = mu.clamp_min(0)
        return float((df + mu * dg).abs().max()), float(mu)

    best = [float("inf"), None, None]

    def keep(f, g, X):
        if (abs(g) if eq else max(g, 0)) <= (8e-5 if eq else 1e-10) and f < best[0]:
            best[:] = [f, X.detach().clone(), g]

    if not eq:
        keep(1, float(con(base)), params(C0))
    lam = 0.0
    pen = 10.0
    trace = []
    total = 0
    # Retain a bracket for equality restoration, including overshoots.
    ends = [None, None]

    def consider(f, g, x):
        keep(f, g, x)
        i = int(g > 0)
        if ends[i] is None or abs(g) < ends[i][0]:
            ends[i] = (abs(g), x.detach().clone())

    for end in cfg["steps"]:
        while total < end:
            lb = t.optim.LBFGS(
                [x],
                max_iter=min(40, end - total),
                max_eval=100,
                history_size=10,
                line_search_fn="strong_wolfe",
                tolerance_change=1e-14,
                tolerance_grad=1e-10,
            )

            def closure():
                lb.zero_grad()
                f, g = calc(x)
                if not t.isfinite(f + g):
                    raise ArithmeticError(name)
                consider(f.item(), g.item(), x)
                b = lam + pen * g
                q = f + (b if eq else b.relu()).square() / (2 * pen)
                q.backward()
                return q

            lb.step(closure)
            steps = lb.state[x]["n_iter"]
            total += max(1, steps)
            with t.no_grad():
                f, g = map(float, calc(x))
                consider(f, g, x)
            kkt, mu = residual(x)
            trace.append(
                dict(
                    name=name,
                    step=total,
                    raw=f * ref,
                    g=g,
                    kkt=kkt,
                    mu=mu,
                    penalty=pen,
                    steps=steps,
                )
            )
            lam = lam + pen * g
            if not eq:
                lam = max(lam, 0.0)
            if abs(g) > 1e-5:
                pen = min(1e4, pen * 2)
            if (
                steps < 2
                and kkt < 1e-6
                and (abs(g) if eq else max(g, 0)) < 1e-6
                and (eq or abs(mu * g) < 1e-6)
            ):
                # A failed line search never certifies convergence. Verify by independent stationarity below.
                if total >= 80:
                    break
        print(name, total, kkt, g, best[0], flush=True)
        if (
            total >= 80
            and kkt <= 1e-6
            and (abs(g) if eq else max(g, 0)) <= 1e-5
            and (eq or abs(mu * g) <= 1e-6)
        ):
            break
    # Project the closest bracket onto the constraint along parameter space.
    if all(ends):
        lo, hi = [e[1] for e in ends]
        with t.no_grad():
            for _ in range(24):
                mid = (lo + hi) / 2
                f, g = map(float, calc(mid))
                keep(f, g, mid)
                if g > 0:
                    hi = mid
                else:
                    lo = mid
    assert best[1] is not None, (name, trace[-1])
    X = best[1].requires_grad_()
    k, mu = residual(X)
    c = strategy(X).detach() if eq or best[0] < 1 else C0
    return c, dict(
        raw=best[0] * ref,
        g=best[2],
        kkt=k,
        mu=mu,
        iterations=total,
        trace=trace,
        status=(
            "fallback"
            if c is C0
            else (
                "converged"
                if k <= 1e-6
                and steps > 1
                and total >= 80
                and (eq or abs(mu * best[2]) <= 1e-6)
                else "approx"
            )
        ),
    )


def audit(c, a, s):
    x = c.cpu().numpy()
    gram = x.T @ x
    idx = np.arange(N).reshape(3, -1).T
    check = np.abs(gram[idx[:, :, None], idx[:, None, :]]).sum((1, 2))
    res = float((a @ c / s - I).norm() / I.norm())
    assert (
        np.isfinite(check).all()
        and abs(check.max() / float(s) ** 2 - 1) < 1e-9
        and res <= 1e-8
    )
    assert (
        not c.triu(1).any()
        and not a.triu(1).any()
        and (c.diag() > 0).all()
        and t.isfinite(a).all()
    )
    return res


def produce(name, prev):
    path = out / (name + ".meta")
    if path.exists():
        return t.tensor(
            np.load(out / (json.loads(path.read_text())["key"] + ".npz"))["C"]
        )
    start = time.time()
    info = dict(status="direct", trace=[])
    if name in ("mf", "B1"):
        c = C0
    elif name in ("iid", "E0"):
        c = I
    elif name[0] == "E":
        c, b = frac(float(name[1:]))
    else:
        c, info = opt(name, prev)
    a, s = effective(c)
    if name.startswith("E") and name != "E0":
        a = s * b
    err = audit(c, a, s)
    key = digest(a)
    l = float(linear(a) / linear(base))
    v = float(a.square().sum() / base.square().sum())
    if name[0] in "ACD":
        assert l / (1 + float(name[1:])) - 1 <= 1e-4
    if name[0] == "B":
        assert abs(v / float(name[1:]) - 1) <= 1e-4
    info.update(
        key=key,
        name=name,
        s=float(s),
        condition=float(t.linalg.cond(c)),
        residual=err,
        Lratio=l,
        ratio=v,
        seconds=time.time() - start,
        gpu_peak=t.cuda.max_memory_allocated() if c.is_cuda else 0,
        rssKB=resource.getrusage(0).ru_maxrss,
    )
    if not (out / (key + ".npz")).exists():
        np.savez(out / (key + ".npz"), C=c.cpu().numpy(), A=a.cpu().numpy(), s=float(s))
    path.with_suffix(".tmp").write_text(json.dumps(info))
    path.with_suffix(".tmp").replace(path)
    print("PASS", name, l, v, info["status"], flush=True)
    return c


def chain(names):
    c = C0
    for n in names:
        c = produce(n, c)


groups = {j: [j + str(w) for w in ws] for j, ws in cfg["grid"].items()}
names = ["mf", "iid"] + sum(groups.values(), [])
if __name__ == "__main__":
    import multiprocessing as mp

    init(633)
    for n in ["mf", "iid", "B1"] + groups["E"]:
        produce(n, C0)
    tasks = [["B0.8", "B0.6"], ["B1.2", "B1.5", "B2"]] + [
        [n] for j in "ACD" for n in groups[j]
    ]
    with mp.get_context("spawn").Pool(17, initializer=init, initargs=(633,)) as pool:
        pool.map(chain, tasks, chunksize=1)
