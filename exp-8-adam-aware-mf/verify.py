from pipeline import *

M = manifest()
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
for name, k in M.items():
    d = np.load(out / (k + ".npz"))
    A, C, s = d["A"], d["C"], d["s"]
    gram = C.T @ C
    b = np.arange(633).reshape(3, -1).T
    check = abs(gram[b[:, :, None], b[:, None, :]]).sum((1, 2)).max()
    assert abs(check - s * s) < 1e-10 and np.all(C.diagonal() > 0)
    assert np.count_nonzero(np.triu(C, 1)) == np.count_nonzero(np.triu(A, 1)) == 0
    assert np.linalg.norm(C @ A / s - np.eye(633)) / np.sqrt(633) < 1e-8
    meta = json.load(open(out / (name + ".meta")))
    assert np.isclose(meta["bias"] + meta["center"], meta["L3"])
    assert np.isclose(meta["signal"] + meta["perturb"], meta["L5"])
    assert np.isclose(meta["diag"] + meta["off"], meta["L2"])
    print(name, np.linalg.norm(C @ A / s - np.eye(633)) / np.sqrt(633), check)
print("PASS")
