from pipeline import *
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, name):
    fig.tight_layout()
    fig.savefig(name + ".png", dpi=160)
    plt.close(fig)


def metrics():
    M = manifest()
    n = 633
    p = 211
    S = np.tri(n)
    H = 0.9 ** np.maximum(np.arange(n)[:, None] - np.arange(n), 0) * S
    H /= H.sum(1, keepdims=True)
    V = 0.999 ** np.maximum(np.arange(n)[:, None] - np.arange(n), 0) * S
    V /= V.sum(1, keepdims=True)
    sig = float(np.load("base633.npz")["lam"]) * 10 / 512
    summary = []
    curves = []
    windows = []
    for name, k in M.items():
        row = json.load(open(out / (name + ".meta")))
        row.pop("trace", None)
        A = np.load(out / (k + ".npz"))["A"] * sig
        K = A @ A.T
        v = K.diagonal()
        row.update(
            name=name,
            mean=v.mean(),
            maximum=v.max(),
            **dict(zip(["q05", "q50", "q95"], np.quantile(v, [0.05, 0.5, 0.95])))
        )
        corr = K / np.sqrt(v[:, None] * v)
        curve = dict(
            name=name,
            step=np.arange(1, n + 1),
            variance=v,
            lag=[corr.diagonal(i).mean() for i in range(n)],
            lag_steps=np.arange(n),
            moment=V @ v,
            moment_var=2 * ((V @ K.__pow__(2)) * V).sum(1),
            moment_diag=2 * (V**2) @ (v**2),
        )
        for kind, B in [("raw", A), ("momentum", H @ A)]:
            c = np.vstack([np.zeros(n), B.cumsum(0)])
            curve[kind] = (c[1:] ** 2).sum(1)
            row[kind + "_sum"] = curve[kind].sum()
            for length in [1, 10, p, n]:
                w = ((c[length:] - c[:-length]) ** 2).sum(1)
                if length == 10:
                    curve[kind + "_10"] = np.r_[np.full(9, np.nan), w]
                i = np.arange(len(w))
                cross = i // p != (i + length - 1) // p
                for group, mask in [
                    ("all", i >= 0),
                    ("cross", cross),
                    ("within", ~cross),
                ]:
                    if mask.any():
                        windows.append(
                            [
                                name,
                                kind,
                                length,
                                group,
                                mask.sum(),
                                w[mask].mean(),
                                w[mask].max(),
                            ]
                        )
        curves.append(pd.DataFrame(curve))
        summary.append(row)
    pd.concat(curves).to_csv("curves.csv", index=False)
    pd.DataFrame(
        windows, columns="name kind length group count mean max".split()
    ).to_csv("windows.csv", index=False)
    pd.DataFrame(summary).to_csv("matrix_metrics.csv", index=False)


def diagnostics():
    rows = []
    history = []
    for stage in ("val", "test"):
        for file in sorted(out.glob(stage + "_*.json")):
            r = json.load(open(file))
            a = np.load(file.with_suffix(".npy")).astype(float)
            assert a.shape == (633, 21)
            w = np.tile([512] * 210 + [480], 3)
            for i, (acc, loss) in enumerate(r["val"]):
                sl = slice(i * 211, (i + 1) * 211)
                v = a[sl].mean(0)
                rows.append(
                    dict(
                        key=r["key"],
                        seed=r["seed"],
                        epoch=i + 1,
                        loss=np.average(a[sl, 0], weights=w[sl]),
                        clip=np.average(a[sl, 1], weights=w[sl]),
                        accuracy=acc,
                        val_loss=loss,
                        weight_decay=0,
                        dot=v[2],
                        cos=v[3],
                        update=v[4],
                    )
                )
            df = pd.DataFrame(
                a,
                columns="loss clip dot cos update v inverse g2 cross z2 decomposition_error cumulative_error uu us ss v05 v50 v95 inv05 inv50 inv95".split(),
            )
            df["key"] = r["key"]
            df["seed"] = r["seed"]
            df["step"] = np.arange(1, 634)
            uu, us, ss = a[:, 12:15].cumsum(0).T
            c = np.maximum(0, us / ss)
            df["c"] = c
            df["r"] = (uu - 2 * c * us + c * c * ss) / ss
            history.append(df)
    pd.DataFrame(rows).to_csv("epochs.csv", index=False)
    pd.concat(history).to_csv("diagnostics.csv", index=False)


if __name__ == "__main__":
    metrics()
