import os, json, sys, hashlib, multiprocessing as mp, traceback, csv, time
from pathlib import Path
import numpy as np

out = Path("out")
cfg = json.load(open("protocol.json"))
groups = {j: [j + str(w) for w in ws] for j, ws in cfg["grid"].items()}
names = ["mf", "iid"] + sum(groups.values(), [])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check():
    assert sha("protocol.json") == Path("protocol.sha256").read_text().split()[0]
    for f, d in cfg["inputs"].items():
        assert sha(f) == d


def entry(n):
    meta = json.loads((out / (n + ".meta")).read_text())
    k = meta["key"]
    a = np.load(out / (k + ".npz"))["A"]
    assert hashlib.sha256(a.tobytes()).hexdigest() == k and meta["residual"] <= 1e-8
    return k


def manifest():
    return {n: entry(n) for n in names}


def result(k, s):
    stage = "val" if s == 2026 else "test"
    r = json.loads((out / f"{stage}_{s}_{k}.json").read_text())
    assert (r["key"], r["seed"], len(r["val"])) == (k, s, 3)
    return r


def select(M):
    rows = []
    for n, k in M.items():
        r = result(k, 2026)
        a, l = r["val"][-1]
        rows.append(
            dict(
                name=n,
                key=k,
                seed=2026,
                accuracy=a,
                loss=l,
                seconds=r["seconds"],
                peak=r["peak"],
                run=sha(out / f"val_2026_{k}.json"),
            )
        )
    assert (
        len(
            {(result(k, 2026)["initial"], result(k, 2026)["order"]) for k in M.values()}
        )
        == 1
    )

    def rank(n):
        a, l = result(M[n], 2026)["val"][-1]
        return -a, l, names.index(n)

    local = {j: min(groups[j], key=rank) for j in "BCDE"}
    choices = dict(A="A", **local, FS="FS", FH="FH", F99="F99", C99="C0.99")
    champ = "C"
    recommend = {
        j: (
            n
            if result(M[n], 2026)["val"][-1][0] > result(M["mf"], 2026)["val"][-1][0]
            else "mf"
        )
        for j, n in choices.items()
    }
    return dict(
        choices=choices,
        recommend=recommend,
        local=local,
        champion=champ,
        primary=[choices[champ], "mf"],
        rows=rows,
        rank=cfg["rank"],
        hashes={
            p: sha(p)
            for p in [
                "protocol.json",
                "protocol.sha256",
                "split.npz",
                "train.py",
                "matrix.py",
                "solver.py",
                "base633.npz",
                "pipeline.py",
                "validation.csv",
            ]
        },
    )


def lock(M):
    if Path("selection.json").exists():
        return locked(M)
    rows = select_after_csv(M)
    with open("selection.json", "x") as f:
        json.dump(rows, f, indent=2)
    os.chmod("selection.json", 0o444)
    return locked(M)


def select_after_csv(M):
    Path("validation.csv").touch()
    rows = select(M)["rows"]
    with open("validation.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return select(M)


def locked(M):
    saved = json.load(open("selection.json"))
    if saved != select(M):
        raise ValueError("锁参与验证记录、矩阵或代码不一致")
    return saved


def approved(key, seed):
    M = manifest()
    a = locked(M)
    assert seed in cfg["test"] and key in {
        M[n] for n in ["mf", "iid", *a["choices"].values()]
    }


def worker(gpu, q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import train

    while (job := q.get()) is not None:
        k, s, stage, smoke = job
        try:
            if stage == "test":
                approved(k, s)
            if smoke and not (out / f"smoke_{s}_{k}.json").exists():
                train.run(k, s, "smoke")
            p = out / f"{stage}_{s}_{k}"
            if not p.with_suffix(".json").exists():
                train.run(k, s, stage)
            if stage == "test":
                train.evaluate_saved(k, s)
        except Exception:
            with open("failures.log", "a") as f:
                print(job, traceback.format_exc(), file=f)
            raise


def launch(stage):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pending = names.copy()
    if stage == "test":
        a = locked(manifest())
        pending = ["mf", "iid", *a["choices"].values()]
    pool = [ctx.Process(target=worker, args=(i, q)) for i in range(4)]
    for p in pool:
        p.start()
    seen = set()
    smoked = set()
    while pending:
        for n in pending.copy():
            if not (out / (n + ".meta")).exists():
                continue
            k = entry(n)
            pending.remove(n)
            if k in seen:
                continue
            seen.add(k)
            for s in (cfg[stage] if stage != "smoke" else [2026]):
                q.put((k, s, stage, stage == "val" and n[0] not in smoked))
            smoked.add(n[0])
        if pending:
            if not any(p.is_alive() for p in pool):
                raise RuntimeError("no workers")
            time.sleep(2)
    for p in pool:
        q.put(None)
    for p in pool:
        p.join()
    assert all(p.exitcode == 0 for p in pool)


if __name__ == "__main__":
    check()
    mode = sys.argv[1]
    if mode == "smoke":
        launch(mode)
    if mode in ["val", "all"]:
        launch("val")
    if mode in ["lock", "all"]:
        print(lock(manifest())["choices"], flush=True)
    if mode in ["test", "all"]:
        launch("test")
