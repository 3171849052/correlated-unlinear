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
    from proxies import audit_row

    trace = []
    summary = []
    curves = []
    windows = []
    spectrum = []
    sensitivity = []
    filters = {
        g: (g ** np.maximum(np.arange(n)[:, None] - np.arange(n), 0) * S) @ H
        for g in cfg["grid"]["C"]
    }
    freq = np.arange(n // 2 + 1) / n
    bands = [(freq < 1 / 211), (freq >= 1 / 211) & (freq < 0.1), freq >= 0.1]
    for name, k in M.items():
        row = json.load(open(out / (name + ".meta")))
        for t in row.pop("trace", []):
            trace.append(
                dict(
                    key=k,
                    name=name,
                    raw=t["normalized"] * row["raw"] / row["objective_ratio"],
                    **t,
                )
            )
        A = np.load(out / (k + ".npz"))["A"] * sig
        work = np.load(out / (name + ".work.npz"))
        for i, (se, block) in enumerate(zip(work["sensitivity"], work["offdiag"])):
            sensitivity.append([name, k, i + 1, se, *block[np.triu_indices(3, 1)]])
        for g, op in filters.items():
            row["J" + str(g)] = np.square(op @ A / sig).sum()
        K = A @ A.T
        v = K.diagonal()
        row.update(
            name=name,
            mean=v.mean(),
            maximum=v.max(),
            **dict(zip(["q05", "q50", "q95"], np.quantile(v, [0.05, 0.5, 0.95]))),
        )
        row.update(
            first10=v[:10].sum() / v.sum(),
            filter_ratio=np.square(H @ A).sum() / v.sum(),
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
        audit_row(row, curve)
        for kind, B in [("raw", A), ("momentum", H @ A)]:
            spec = np.square(np.abs(np.fft.rfft(B, axis=0, norm="ortho"))).sum(1)
            spec[1:] *= 2
            assert np.isclose(spec.sum(), np.square(B).sum(), rtol=1e-12, atol=0)
            for label, mask in zip(["low", "middle", "high"], bands):
                row[kind + "_" + label] = spec[mask].sum()
                row[kind + "_" + label + "_share"] = spec[mask].sum() / spec.sum()
            if kind == "raw":
                rawspec = spec
            else:
                for i, hz in enumerate(freq):
                    spectrum.append(
                        [
                            name,
                            k,
                            hz,
                            rawspec[i],
                            spec[i],
                            rawspec[i] / rawspec.sum(),
                            spec[i] / spec.sum(),
                            spec[i] / rawspec[i],
                        ]
                    )
                for label in ["low", "middle", "high"]:
                    row["filter_" + label] = (
                        row["momentum_" + label] / row["raw_" + label]
                    )
            c = np.vstack([np.zeros(n), B.cumsum(0)])
            curve[kind] = (c[1:] ** 2).sum(1)
            row[kind + "_sum"] = curve[kind].sum()
            row[kind + "_end"] = curve[kind][-1]
            for length in cfg["windows"]:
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
                    if True:
                        windows.append(
                            [
                                name,
                                kind,
                                length,
                                group,
                                mask.sum(),
                                w[mask].mean() if mask.any() else np.nan,
                                w[mask].max() if mask.any() else np.nan,
                            ]
                        )
        curves.append(pd.DataFrame(curve))
        summary.append(row)
    pd.concat(curves).to_csv("curves.csv", index=False)
    windows = pd.DataFrame(
        windows, columns="name kind length group count mean max".split()
    )
    windows["key"] = windows.name.map(M)
    for col in ["mean", "max"]:
        windows[col + "_ratio"] = windows[col] / windows.groupby(
            ["kind", "length", "group"]
        )[col].transform("first")
    windows.to_csv("windows.csv", index=False)
    pd.DataFrame(
        sensitivity, columns="name key position bound_squared x12 x13 x23".split()
    ).to_csv("sensitivity.csv", index=False)
    sp = pd.DataFrame(
        spectrum,
        columns="name key frequency raw momentum raw_share momentum_share filter_ratio".split(),
    )
    for col in ["raw", "momentum"]:
        sp[col + "_ratio"] = sp[col] / sp.groupby("frequency")[col].transform("first")
    sp.to_csv("spectrum.csv", index=False)
    frame = pd.DataFrame(summary)
    for (
        col
    ) in "mean maximum raw_end raw_sum momentum_end momentum_sum noise normalized energy projection before_relative after_relative uneven logD logVr".split():
        frame[col + "_ratio"] = frame[col] / frame[col].iloc[0]
    extra = [
        c
        for c in frame
        if c.startswith(("raw_", "momentum_", "J", "start", "filter_"))
        or c in ["first10", "q05", "q50", "q95", "peak_to_mean"]
    ]
    for c in extra:
        if not c.endswith("_ratio") or c == "filter_ratio":
            frame[c + "_ratio"] = frame[c] / frame[c].iloc[0]
    frame["protocol"] = sha("protocol.json")
    frame["commit"] = cfg["commit"]
    frame.to_csv("matrix_metrics.csv", index=False)
    frame[
        ["name", "key", "filter_ratio"]
        + [c for c in frame if any(x in c for x in ("_high", "_low", "_middle"))]
    ].to_csv("bands.csv", index=False)
    pd.DataFrame(trace).to_csv("solver_trace.csv", index=False)


def diagnostics():
    M = manifest()
    rows = []
    history = []
    for stage in ("val", "test"):
        for file in sorted(out.glob(stage + "_*.json")):
            r = json.load(open(file))
            a = np.load(file.with_suffix(".npy")).astype(float)
            assert a.shape == (633, 24)
            key = r["key"]
            nameset = "|".join(n for n, v in M.items() if v == key)
            ref = np.load(out / f"{stage}_{r['seed']}_{M['mf']}.npy").astype(float)
            factor = np.sqrt(ref[:, 12].sum() / a[:, 12].sum())
            w = np.tile([512] * 210 + [480], 3)
            for i, (acc, loss) in enumerate(r["val"]):
                sl = slice(i * 211, (i + 1) * 211)
                v = a[sl].mean(0)
                rows.append(
                    dict(
                        key=r["key"],
                        names=nameset,
                        run=sha(file),
                        seconds=r["seconds"],
                        peak=r["peak"],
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
                columns="loss clip dot cos update v inverse g2 cross z2 decomposition_error cumulative_error uu us ss v05 v50 v95 inv05 inv50 inv95 CUU CUS CSS".split(),
            )
            df["key"] = r["key"]
            df["seed"] = r["seed"]
            df["step"] = np.arange(1, 634)
            uu, us, ss = a[:, 12:15].cumsum(0).T
            c = np.maximum(0, us / ss)
            df["c"] = c
            df["r"] = (uu - 2 * c * us + c * c * ss) / ss
            df["run"] = sha(file)
            df["names"] = nameset
            df["epoch"] = (df.step - 1) // 211 + 1
            cu, cs, ss = a[:, 21:].cumsum(0).T
            b = np.maximum(0, cs / cu)
            df["b"] = b
            df["unscaled"] = (cu - 2 * cs + ss) / ss
            df["scaled"] = (cu * b * b - 2 * cs * b + ss) / ss
            df["match"] = factor
            df["matched_error"] = (cu * factor**2 - 2 * cs * factor + ss) / ss
            df["matched_energy"] = cu * factor**2
            history.append(df)
    pd.DataFrame(rows).to_csv("epochs.csv", index=False)
    h = pd.concat(history)
    for col in [
        "v",
        "inverse",
        "v05",
        "v50",
        "v95",
        "inv05",
        "inv50",
        "inv95",
        "update",
        "g2",
        "z2",
    ]:
        index = h.set_index(["seed", "step"])
        h[col + "_ratio"] = (
            h[col].values / index[index.key == M["mf"]][col].reindex(index.index).values
        )
    h[
        (h.step <= 10) | ((h.step - 212).abs() <= 10) | ((h.step - 423).abs() <= 10)
    ].to_csv("boundaries.csv", index=False)
    h.to_csv("diagnostics.csv", index=False)
    cols = "loss clip dot cos update v inverse g2 cross z2 decomposition_error v05 v50 v95 inv05 inv50 inv95".split()
    keys = ["names", "key", "run", "seed", "epoch"]
    g = h.groupby(keys)
    g[cols].mean().join(
        g[
            "b scaled unscaled c r cumulative_error match matched_error matched_energy".split()
        ].last()
    ).reset_index().to_csv("diagnostic_epochs.csv", index=False)


if __name__ == "__main__":
    metrics()
