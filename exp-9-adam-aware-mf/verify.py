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
for name, k in manifest().items():
    d = np.load(out / (k + ".npz"))
    A, C, s = d["A"], d["C"], float(d["s"])
    assert np.linalg.norm(C @ A / s - np.eye(633)) / np.sqrt(633) <= 1e-8
    assert (
        abs(
            max(abs(C[:, i::211].T @ C[:, i::211]).sum() for i in range(211)) / s**2 - 1
        )
        < 1e-9
    )
    assert np.isfinite(A).all() and (C.diagonal() > 0).all() and not np.triu(A, 1).any()
    ratio = np.square(A.cumsum(0)).sum() / float(m.linear(m.base))
    v = np.square(A).sum() / float(m.base.square().sum())
    if name[0] == "B":
        assert abs(v / float(name[1:]) - 1) <= 1e-4
    if name[0] in "ACD":
        assert ratio / (1 + float(name[1:])) - 1 <= 1e-4
    print(name, ratio, v)
print("PASS")
