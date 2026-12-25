import matrix as m
import numpy as np, torch as t

m.init(633)


def audit_row(row, curve):
    d = np.load(m.out / (row["key"] + ".npz"))
    a, c = t.tensor(d["A"]), t.tensor(d["C"])
    m.audit(c, a, float(d["s"]))
    assert t.allclose(m.effective(c)[0], a, atol=1e-9, rtol=1e-9)
    r = a.square().sum(1)
    vr = m.V @ r
    D = m.prec(a)
    curve.update(Vr=vr.numpy(), D=D.numpy())

    def diff(x):
        return float(x.log().diff().square().sum())

    row.update(
        peak=int(r.argmax()) + 1,
        peak_to_mean=float(r.max() / r.mean()),
        concentrated=bool(r.max() > 10 * r.mean()),
        uneven=float(m.objective(a, "C")),
        logVr=diff(vr),
        logD=diff(D),
        Dchange=float((D.diff() / D[:-1]).abs().mean()),
        Vrchange=float((vr.diff() / vr[:-1]).abs().mean()),
        normalized=float(m.objective(a, "A")),
    )
    y, h = m.response(a)
    b = m.fit(y, h)
    y, h = m.response(a, 128)
    z = (m.sig * a) @ m.samples(128)
    u = m.u(z)
    row.update(
        b=float(b),
        b_holdout=float(m.fit(y, h)),
        projection=float((h * y).mean() / h.square().mean()),
        noise=float(u.cumsum(0).square().sum(0).mean()),
        energy=float(u.square().sum(0).mean()),
    )
    for start in [1, 11, 212, 423]:
        q = u[start - 1 :].cumsum(0).square().mean(1).numpy()
        curve["start" + str(start)] = np.r_[np.full(start - 1, np.nan), q]
        row["start" + str(start)] = q.sum()
    for tag, a1 in [("before", 1), ("after", b)]:
        err = a1 * y - h
        bias = err.mean(2).square().mean()
        var = err.var(2, unbiased=False).mean()
        assert t.allclose(bias + var, err.square().mean())
        row[tag + "_bias"] = float(bias * 633)
        row[tag + "_center"] = float(var * 633)
        row[tag + "_bias_share"] = float(bias / (bias + var))
        row[tag + "_variance_share"] = float(var / (bias + var))
        row[tag + "_relative"] = float((bias + var) / h.square().mean())
