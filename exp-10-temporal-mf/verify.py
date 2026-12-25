from pipeline import *

a = np.load("split.npz")
assert len(a["val"]) == 12000 and len(a["ids"]) == 108000
for s in cfg["val"] + cfg["test"]:
    import torch

    order = a["ids"][
        torch.randperm(
            108000, generator=torch.Generator().manual_seed(s + 3000)
        ).numpy()
    ]
    assert len(np.unique(order)) == 108000
    ids = np.tile(order, 3)
    steps = np.tile(np.arange(108000) // 512, 3) + np.repeat([0, 211, 422], 108000)
    assert np.all(
        np.diff(steps[np.argsort(ids, kind="stable")].reshape(-1, 3), axis=1) == 211
    )
import matrix as m

m.init(633)
check()
import pandas as pd

M = manifest()
assert M["C1"] == M["A"]
rows = []
for name, k in M.items():
    d = np.load(out / (k + ".npz"))
    A, C, s = d["A"], d["C"], float(d["s"])
    assert np.isfinite(A).all() and np.isfinite(C).all() and (np.diag(C) > 0).all()
    assert not np.triu(A, 1).any() and not np.triu(C, 1).any()
    check = np.stack([C[:, i::211].T @ C[:, i::211] / s**2 for i in range(211)])
    bound = np.abs(check).sum((1, 2)).max()
    assert abs(bound - 1) <= 1e-8
    if not name.startswith("F"):
        assert (
            np.max(abs(check[:, np.triu_indices(3, 1)[0], np.triu_indices(3, 1)[1]]))
            < 1e-8
        )
    residual = np.linalg.norm(C @ A / s - np.eye(633)) / np.sqrt(633)
    assert residual <= 1e-8
    w = np.load(out / (name + ".work.npz"))["W"]
    meta = json.load(open(out / (name + ".meta")))
    assert hashlib.sha256(w.tobytes()).hexdigest() == meta["workload"]
    y = m.H.numpy() @ A
    ref = m.base.numpy()

    def j(n, a):
        h = m.H.numpy() @ a
        if n[0] == "D":
            lens = cfg["windows"]
            weights = np.power(np.array(lens, float), float(n[1:]))

            def window(q, i):
                u = np.vstack([np.zeros(633), q.cumsum(0)])
                return np.square(u[i:] - u[:-i]).sum() / (634 - i)

            return np.average(
                [window(h, i) / window(m.H.numpy() @ ref, i) for i in lens],
                weights=weights,
            )
        if n[0] == "B":
            x = float(n[1:])
            b = m.H.numpy() @ ref
            return (1 - x) * np.square(h.cumsum(0)).sum() / np.square(
                b.cumsum(0)
            ).sum() + x * np.square(h).sum() / np.square(b).sum()
        if n in ["mf", "iid", "FS"]:
            return np.square(a.cumsum(0)).sum()
        g = 0.99 if n == "F99" else 1 if n in ["A", "FH"] else float(n[1:])
        acc = 0.0
        v = 0.0
        for r in h:
            acc = g * acc + r
            v += acc @ acc
        return v

    raw = j(name, A)
    assert np.isclose(raw, meta["raw"], rtol=1e-9) and np.isclose(
        raw, np.square(w @ A).sum(), rtol=1e-9
    )
    if name.startswith("F"):
        orig = np.load(out / (M[meta["source"]] + ".npz"))["A"]
        assert raw <= j(name, orig) * (1 + 1e-9)
    dev = float(abs(np.square(A).sum() / np.square(ref).sum() - 1))
    mx = float(abs(np.square(A).sum(1) / np.square(ref).sum(1) - 1).max())
    if name[0] == "B":
        assert dev <= 1e-4
    if name[0] == "E":
        assert mx <= 1e-4
    rows.append(
        dict(
            name=name,
            key=k,
            bound=bound,
            reconstruction=residual,
            mean_error=dev,
            max_error=mx,
            raw=raw,
        )
    )
pd.DataFrame(rows).to_csv("checks.csv", index=False)
print("PASS", len(rows))
