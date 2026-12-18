import hashlib, json, numpy as np
from pathlib import Path

o = Path("outputs")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gate():
    a = json.loads((o / "stage1_acceptance.json").read_text())
    assert a["passed"] and a["eval"][-1]["accuracy"] > a["eval"][0]["accuracy"]
    for name, h in a["hashes"].items():
        assert sha(o / name) == h
    cfg = json.loads((o / "config.json").read_text())
    k, n, B = map(cfg.get, ["k", "N", "B"])
    b = (n + B - 1) // B
    I = np.load(o / "indices.npy")
    assert (
        I.shape == (k, n)
        and (I == I[0]).all()
        and np.array_equal(np.sort(I[0]), np.arange(n))
    )
    assert k * b == cfg["T"] and k == 3 and B == 512
    return k * b, B, k
