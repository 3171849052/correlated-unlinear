import torch as t, numpy as np, json, hashlib, time, resource, sys
from pathlib import Path

t.set_default_dtype(t.float64)
t.set_num_threads(1)
cfg = json.load(open("protocol.json"))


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


def forget(g):
    a = t.arange(N)
    return (g ** (a[:, None] - a).clamp_min(0)) * S


def window(k):
    return S[k - 1 :] - t.cat([t.zeros(1, N), S[: N - k]])


def workload(n):
    if n in ["mf", "iid", "FS"]:
        return S
    if n in ["A", "FH"]:
        return S @ H
    if n == "F99":
        n = "C0.99"
    x = float(n[1:])
    if n[0] in "CE":
        return forget(x) @ H
    if n[0] == "B":
        terms = [(1 - x, S @ H), (x, H)]
    else:
        lengths = [k for k in cfg["windows"] if k <= N]
        terms = [(k**x, window(k) @ H) for k in lengths]
    return t.cat(
        [
            w * (p / sum(a for a, b in terms)) ** 0.5 / (w @ base).norm()
            for p, w in terms
        ]
    )


def save(n, c, a, s, w, info):
    err = audit(c, a, s)
    k = digest(a)
    x = c.T @ c / s**2
    blocks = t.stack([x[i::p, i::p] for i in range(p)])
    sens2 = blocks.abs().sum((1, 2))
    off = blocks - t.diag_embed(blocks.diagonal(dim1=1, dim2=2))
    assert float(sens2.max()) <= 1 + 1e-8
    if not n.startswith("F"):
        assert off.abs().max() < 1e-8
    v = a.square().sum(1)
    ref = base.square().sum(1)
    dev = (
        float((v / ref - 1).abs().max())
        if n[0] == "E"
        else abs(float(v.sum() / ref.sum()) - 1) if n[0] == "B" else 0.0
    )
    assert dev <= 1e-4
    obj = float((w @ a).square().sum())
    info.update(
        name=n,
        key=k,
        residual=err,
        s=float(s),
        condition=float(t.linalg.cond(c)),
        deviation=dev,
        offdiag=float(off.abs().max()),
        raw=obj,
        objective_ratio=obj / float((w @ base).square().sum()),
        Lratio=float(linear(a) / linear(base)),
        ratio=float(v.sum() / ref.sum()),
        cov_change=float((a @ a.T - base @ base.T).norm() / (base @ base.T).norm()),
        workload=digest(w),
    )
    if not (out / (k + ".npz")).exists():
        np.savez(out / (k + ".npz"), A=a.numpy(), C=c.numpy(), s=float(s))
    np.savez(
        out / (n + ".work.npz"),
        W=w.numpy(),
        sensitivity=sens2.numpy(),
        offdiag=off.numpy(),
    )
    path = out / (n + ".meta")
    path.with_suffix(".tmp").write_text(json.dumps(info))
    path.with_suffix(".tmp").replace(path)
    print(n, k[:8], info["status"], info["objective_ratio"], dev, flush=True)


if __name__ == "__main__":
    init(633)
    for n, c in [("mf", C0), ("iid", I)]:
        a, s = effective(c)
        if n == "iid":
            assert (
                abs(float(linear(a) / linear(base)) - 39.47) < 0.01
                and abs(float(a.square().sum() / base.square().sum()) - 0.2875) < 0.0001
            )
        save(n, c, a, s, S, dict(status="baseline", trace=[]))
