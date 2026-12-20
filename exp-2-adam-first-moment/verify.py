from design import np, json, out, o, scale, T, b, k, sha, W
import csv
from PIL import Image

meta = json.loads((out / "design.json").read_text())
matrix = np.load(out / "strategy.npz")
assert sha(out / "strategy.npz") == meta["strategy_hash"]
d = np.load(o / "G.npy", mmap_mode="r").shape[1]
expected = (
    d
    * scale**2
    * np.stack([k * (W**2).sum(1), meta["s_M"] ** 2 * (matrix["L"] ** 2).sum(1)])
)
prev = None
for folder in sorted(out.glob("r[0-9]*"), key=lambda f: int(f.name[1:])):
    R = int(folder.name[1:])

    def read(name):
        return np.loadtxt(folder / (name + ".csv"), skiprows=1, delimiter=",")

    data = read("per_seed").reshape(R, T, 7)
    means = read("mean")
    steps = np.arange(T)
    assert (data[:, :, 0] == 20261218 + 1000 * np.arange(R)[:, None]).all()
    assert (data[:, :, 1:3] == means[:, :2]).all()
    assert (means[:, 0] == steps // b + 1).all() and (means[:, 1] == steps + 1).all()
    assert np.isfinite(data).all() and data[:, :, 3:].min() >= 0
    np.testing.assert_allclose(means[:, 2:], data[:, :, 3:].mean(0), rtol=1e-13)
    if prev is not None:
        np.testing.assert_array_equal(prev, data[: len(prev)])
    prev = data
    with (folder / "intervals.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * T
    for n, row in enumerate(rows):
        i, j = divmod(n, 4)
        assert (
            int(row["step"]) == i + 1
            and row["group"] == ["iid_m", "mf_m", "mf_clean_v", "mf_noisy_v"][j]
        )
        assert (
            0 <= float(row["lower"]) <= means[i, j + 2] <= float(row["upper"]) < np.inf
        )
    for name in ["all", "moment", "second_moment"]:
        Image.open(folder / (name + ".png")).verify()
    errors = np.abs(means[:, 2:4].T / expected - 1).max(1)
    assert max(errors) < 0.01
    print(R, "max deviations from analytic expectations", errors)
    # At step 1 the bias-corrected first moment equals the raw noise.
    if R in (5, 20):
        first = sum(
            np.load(o / f"block{rank}_{R}.npz")["data"][:, 0, 0, 0] for rank in range(4)
        )
        np.testing.assert_allclose(data[:, 0, 3], first, rtol=1e-12)
    print(means[b - 1 :: b])

# For feasible X, tr(DX)=sum(weights) for any PSD block D having
# constant diagonal within each participation block. Nuclear norm
# ||W sqrt(D)||_* <= ||W X^(-1/2)||_F ||X^(1/2) sqrt(D)||_F.
from scipy.linalg import solve_triangular

C = matrix["C"]
H = solve_triangular(C, matrix["L"].T, lower=True)
gradient = H @ H.T
root = np.zeros_like(C)
weights = []
for rows in matrix["pi"] - 1:
    ix = np.ix_(rows, rows)
    block = gradient[ix]
    weight = block.trace() / k
    np.fill_diagonal(block, weight)
    eig, U = np.linalg.eigh(block)
    shift = max(0.0, -eig.min()) + 1e-10 * weight
    root[ix] = (U * np.sqrt(eig + shift)) @ U.T
    weights.append(weight + shift)
bound = np.linalg.svd(W @ root, compute_uv=False).sum() ** 2 / sum(weights)
print(
    "restricted objective lower bound (floating point)",
    bound,
    "relative gap",
    meta["mf"] / bound - 1,
)
