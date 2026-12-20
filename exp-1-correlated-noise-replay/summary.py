from gate import *
import pandas as pd, sys

R = int(sys.argv[1])
T, B, k = gate()
G = np.load(o / "G.npy", mmap_mode="r")
J = G[0] != 0
print(
    "regular",
    J.sum(),
    len(J),
    "v1 corrected quantiles",
    np.quantile(G[0].astype(float) ** 2, [0, 0.001, 0.01, 0.5]),
)
chunks = [np.load(o / f"block{i}_{R}.npz") for i in range(4)]
data = sum(c["data"] for c in chunks)
sumsq = sum(c["sumsq"] for c in chunks)
names = list(chunks[0]["names"])
assert np.isfinite(data).all()
path = o / f"r{R}"
path.mkdir(exist_ok=True)
if R > 5:
    pilot = sum(np.load(o / f"block{i}_5.npz")["data"] for i in range(4))
    np.testing.assert_allclose(data[:5], pilot, rtol=1e-9, atol=1e-16)
K = np.load(o / "mf.npz")["K"]
steps = np.arange(1, T + 1)
frames = []
for j, mech in enumerate(["IID", "MF"]):
    df = pd.DataFrame(data[:, j].mean(0).T, columns=names)
    df["step"] = steps
    df["epoch"] = (steps - 1) // (T // k) + 1
    df["mechanism"] = mech
    df["var"] = K[j].diagonal()
    df["sgd_exact"] = K[j].cumsum(0).cumsum(1).diagonal() * 5e-5**2 * len(J)
    assert abs(df.sgd_all.sum() / df.sgd_exact.sum() - 1) < 0.01
    df["v_bias"] = df["var"].ewm(alpha=0.001, adjust=True).mean()
    df["v_bias_raw"] = df.v_bias * (1 - 0.999**steps)
    df["e1"] = np.sqrt(df.err1 / df.adam)
    df["e2"] = np.sqrt(df.high / df.adam)
    for l, name in enumerate(["second", "adam_all"]):
        df[name + "_bias2"] = (sumsq[j, l] - R * df[name]) / (R * (R - 1))
        df[name + "_variance"] = df[name] - df[name + "_bias2"]
    frames.append(df)
    print(
        mech,
        "trajectory e1,e2,excluded",
        np.sqrt(df.err1.sum() / df.adam.sum()),
        np.sqrt(df.high.sum() / df.adam.sum()),
        df.excluded.sum() / df.adam_all.sum(),
    )
pd.concat(frames).to_csv(path / "means.csv", index=False)
raw = pd.DataFrame(data.transpose(0, 1, 3, 2).reshape(-1, len(names)), columns=names)
raw["step"] = np.tile(steps, 2 * R)
raw["rep"] = np.repeat(np.arange(R), 2 * T)
raw["mechanism"] = np.tile(np.repeat(["IID", "MF"], T), R)
raw.to_csv(path / "samples.csv.gz", index=False)
cols = ["sgd", "first", "le2", "adam", "sgd_all", "adam_all", "second", "high"]


def derive(x):
    r = x[:, 1] / x[:, 0]
    d = dict(zip(cols, r.T))
    d.update(
        L1=r[:, 1] - r[:, 0],
        L2=r[:, 2] - r[:, 1],
        Lh=r[:, 3] - r[:, 2],
        Ltotal=r[:, 3] - r[:, 0],
    )
    for i, c in enumerate(cols):
        d["gain_" + c] = x[:, 0, i] - x[:, 1, i]
    d["gain_delta2"] = d["gain_le2"] - d["gain_first"]
    d["gain_deltah"] = d["gain_adam"] - d["gain_le2"]
    return pd.DataFrame(d)


x = data[:, :, [names.index(c) for c in cols]]
tot = x.sum(-1)
rng = np.random.default_rng(42)
counts = rng.multinomial(R, np.ones(R) / R, size=10000)
ci = derive(np.einsum("nr,rij->nij", counts / R, tot)).quantile([0.025, 0.975]).T
ci.columns = ["low", "high"]
ci.insert(0, "estimate", derive(tot.mean(0, keepdims=True)).iloc[0])
ci.loc["sgd_exact"] = [frames[1].sgd_exact.sum() / frames[0].sgd_exact.sum()] * 3
print(ci)
ci.to_csv(path / "trajectory.csv")
dyn = derive(x.mean(0).transpose(2, 0, 1))
for i, name in enumerate(cols[:6]):
    # Pointwise paired bootstrap, distinct from simultaneous bands.
    ratios = (counts[:2000] @ x[:, 1, i]) / (counts[:2000] @ x[:, 0, i])
    dyn[name + "_low"], dyn[name + "_high"] = np.quantile(
        ratios, [0.025, 0.975], axis=0
    )
dyn["step"] = steps
dyn.to_csv(path / "dynamic.csv", index=False)
if "strata" in chunks[0]:
    rows = []
    groups = sum(chunk["strata"] for chunk in chunks)
    for j, mech in enumerate(["IID", "MF"]):
        np.testing.assert_allclose(
            groups[j].sum(0), frames[j][["second", "adam_all"]].sum().values, rtol=1e-10
        )
        for upper, count, (s, a) in zip(
            chunks[0]["cuts"], chunks[0]["counts"], groups[j]
        ):
            rows.append(
                dict(
                    mechanism=mech,
                    vhat1_upper=upper,
                    count=count,
                    second=s,
                    adam_all=a,
                    second_share=s / groups[j, :, 0].sum(),
                    true_share=a / groups[j, :, 1].sum(),
                )
            )
    pd.DataFrame(rows).to_csv(path / "strata.csv", index=False)
