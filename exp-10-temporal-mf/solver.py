import matrix as m, torch as t, numpy as np, time, json, sys, resource
from pathlib import Path


def inner(a, b):
    return (a * b).sum()


class Gram:
    def __init__(self, n, work, device):
        self.n = n
        self.relax = n.startswith("F")
        self.eq = n[0] if n[0] in "BE" else None
        self.i = t.arange(m.N, device=device).reshape(3, -1).T
        self.idx = (self.i[:, :, None], self.i[:, None, :])
        self.I = t.eye(m.N, device=device)
        self.ref = m.base.square().sum(1).to(device)
        self.g = (work.T @ work / float((work @ m.base).square().sum())).to(device)

    def proj(self, x, kind=0):
        # Affine projection for the Gram blocks, or tangent projection if kind=0.
        b = x[self.idx]
        if self.relax:
            assert kind == 1
            v = b.flatten(1).abs()
            u = v.sort(1, descending=True).values
            tau = (
                ((u.cumsum(1) - 1) / t.arange(1, 10, device=x.device))
                .amax(1)
                .clamp_min(0)
            )
            block = b.sign() * (b.abs() - tau[:, None, None]).relu()
        else:
            a = b.diagonal(dim1=1, dim2=2)
            block = t.diag_embed(a + (kind - a.sum(1, True)) / 3)
        y = x.clone()
        y[self.idx] = block
        return (y + y.T) * 0.5

    def inverse(self, x):
        l, err = t.linalg.cholesky_ex(x)
        if err.item():
            return None
        return t.cholesky_inverse(l)

    def normal(self, y, d):
        # J dX = -diag(Y dX Y) where Y = X^-1. Compute J P J^T without storing J.
        if self.eq == "B":
            z = self.proj(y @ y)
            return z * (d / z.square().sum())
        a, b, c = y.chunk(3, 0)
        removed = t.cat(
            [
                (a * a + b * b + c * c) / 3**0.5,
                2**0.5 * a * b,
                2**0.5 * b * c,
                2**0.5 * a * c,
            ]
        )
        K = (y @ y).square() - removed.T @ removed
        u = t.linalg.solve(K, d)
        return self.proj((y * u) @ y)

    def violation(self, y):
        if self.eq == "B":
            return y.trace() - self.ref.sum()
        return y.diag() - self.ref

    def retract(self, x):
        for _ in range(9):
            y = self.inverse(x)
            if y is None:
                return None
            if not self.eq:
                return x, y
            d = self.violation(y)
            if (
                d / (self.ref.sum() if self.eq == "B" else self.ref)
            ).abs().max() < 1e-9:
                return x, y
            x = self.proj(x + self.normal(y, d), 1)
        return None

    def gradient(self, x, y):
        r = -(y @ self.g @ y)
        if self.relax:
            return r
        z = self.proj(r)
        if self.eq:
            rhs = inner(z, y @ y) if self.eq == "B" else (y @ z @ y).diag()
            z = z - self.normal(y, rhs)
        return z

    def gap(self, x, y):
        # Block dual witness, support function of each feasible block equals max diagonal.
        h = y @ self.g @ y
        blocks = h[self.idx]
        d = t.zeros_like(h)
        d[self.idx] = blocks
        vals, vec = t.linalg.eigh(d.cpu())
        root = (vec * vals.clamp_min(0).sqrt()) @ vec.T
        trace = float(
            t.linalg.eigvalsh(root @ self.g.cpu() @ root).clamp_min(0).sqrt().sum()
        )
        cost = float(blocks.diagonal(dim1=1, dim2=2).amax(1).sum())
        dual = trace**2 / cost
        return dict(
            dual_lower=dual,
            gap=float(inner(self.g, y)) - dual,
            dual_residual=max(0, -float(vals.min())),
            primal_residual=float((x[self.idx].abs().sum((1, 2)) - 1).max().relu()),
        )

    def solve(self, c):
        x = (c.T @ c).to(self.g.device)
        x = self.proj(x, 1)
        x, y = self.retract(x)
        g = self.gradient(x, y)
        f = float(inner(self.g, y))
        best = (f, x, y)
        hist = []
        trace = []
        scale = 1.0
        total = 0
        stalls = 0

        def res(x, g):
            return float((x - self.proj(x - g, 1) if self.relax else g).abs().max())

        for end in m.cfg["steps"]:
            while total < end:
                total += 1
                r = res(x, g)
                if total == 1 or total % 10 == 0:
                    trace.append(dict(step=total, normalized=f, kkt=r, backtracks=0))
                if r < 1e-10:
                    break
                v = g
                alphas = []
                for s, z, rho in reversed(hist):
                    a = inner(s, v) * rho
                    alphas.append(a)
                    v = v - a * z
                v = v * scale
                for (s, z, rho), a in zip(hist, reversed(alphas)):
                    v = v + s * (a - inner(z, v) * rho)
                if not self.relax and self.eq:
                    v = v - self.normal(
                        y, inner(v, y @ y) if self.eq == "B" else (y @ v @ y).diag()
                    )
                for back in range(26):
                    trial = self.retract(self.proj(x - v * 2.0 ** (-back), 1))
                    if trial is None:
                        continue
                    xx, yy = trial
                    ff = float(inner(self.g, yy))
                    if ff <= f + 1e-4 * min(0, float(inner(g, xx - x))) and ff < f:
                        break
                else:
                    hist.clear()
                    scale = 1.0
                    stalls += 1
                    if r <= 1e-6 or stalls >= 4:
                        break
                    continue
                trace[-1]["backtracks"] += back
                gg = self.gradient(xx, yy)
                s = xx - x
                z = gg - g
                den = inner(s, z)
                if den > 1e-25:
                    scale = float((den / inner(z, z)).clamp(1e-4, 1e6))
                    if not self.relax:
                        hist.append((s, z, 1 / den))
                        hist = hist[-10:]
                else:
                    hist.clear()
                    scale = 1.0
                x, y, g, f = xx, yy, gg, ff
                if f < best[0]:
                    best = (f, x, y)
            r = res(x, g)
            trace.append(dict(step=total, normalized=f, kkt=r, backtracks=0))
            print(self.n, total, f, r, stalls, flush=True)
            if r <= 1e-6:
                break
            stalls = 0
            hist = []
            scale = 1.0
        f, x, y = best
        r = res(x, self.gradient(x, y))
        info = dict(
            trace=trace,
            kkt=r,
            iterations=total,
            status="converged" if r <= 1e-6 else "approx",
            stalls=sum(a["step"] == total for a in trace) if stalls else 0,
        )
        if not self.eq:
            info.update(self.gap(x, y))
        L = t.linalg.cholesky(x.cpu().flip([0, 1]))
        return L.T.flip([0, 1]), info


def produce(n, device):
    path = m.out / (n + ".meta")
    if path.exists():
        return
    start = time.time()
    if device == "cuda":
        t.cuda.reset_peak_memory_stats()
    source = {"FS": "mf", "FH": "A", "F99": "C0.99", "C1": "A"}.get(n, "mf")
    parent = json.loads((m.out / (source + ".meta")).read_text())
    old = np.load(m.out / (parent["key"] + ".npz"))
    w = m.workload(n)
    origin = t.tensor(old["C"]) / float(old["s"])
    init = t.tensor(old["A"])
    if n == "C1":
        info = dict(status=parent["status"], trace=[], kkt=parent["kkt"], iterations=0)
        c = origin
        a = init
        s = t.tensor(1.0)
    else:
        solver = Gram(n, w, device)
        c, info = solver.solve(origin)
        a, s = m.effective(c)
        if (w @ a).norm() >= (w @ init).norm():
            a = init
            c = origin
            s = t.tensor(1.0)
            info["retained_initial"] = True
        assert (w @ a).norm() <= (w @ init).norm() * (1 + 1e-10)
    info.update(
        source=source,
        improvement=1 - float((w @ a).square().sum() / (w @ init).square().sum()),
        seconds=time.time() - start,
        rssKB=resource.getrusage(0).ru_maxrss,
        gpu_peak=t.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    m.save(n, c, a, s, w, info)


if __name__ == "__main__":
    m.init(633)
    for n in sys.argv[1:]:
        produce(n, "cuda" if t.cuda.is_available() else "cpu")
