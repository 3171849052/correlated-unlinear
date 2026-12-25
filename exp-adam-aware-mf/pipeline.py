import os, json, sys, hashlib, multiprocessing as mp, traceback, csv
from pathlib import Path
import numpy as np

out = Path("out")
cfg = json.load(open("config.json"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest():
    from matrix import names

    M = {}
    for n in names:
        meta = out / (n + ".meta")
        k = json.loads(meta.read_text())["key"]
        path = out / (k + ".npz")
        assert hashlib.sha256(np.load(path)["A"].tobytes()).hexdigest() == k
        M[n] = k
    return M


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
        return -a, l, float(n.split("_")[1]) if "_" in n and n != "4_1" else 0

    choices = {"iid": "iid", "mf": "mf"}
    for j in range(1, 6):
        choices[str(j)] = (
            "4_1"
            if j == 4
            else min(["mf"] + [n for n in M if n.startswith(str(j) + "_")], key=rank)
        )
    champ = min(choices, key=lambda j: rank(choices[j]))
    return dict(
        choices=choices,
        champion=champ,
        rows=rows,
        rank="max accuracy, min loss, min lambda",
        hashes={
            p: sha(p)
            for p in [
                "config.json",
                "split.npz",
                "train.py",
                "matrix.py",
                "base633.npz",
                "budget.txt",
                "pipeline.py",
            ]
        },
    )


def worker(gpu, q, stage):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import train

    while (job := q.get()) is not None:
        try:
            train.run(*job, stage)
        except Exception:
            with open("failures.log", "a") as f:
                print(job, traceback.format_exc(), file=f)
            raise


def launch(M, stage):
    keys = list(dict.fromkeys(M.values()))
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    jobs = [(k, s) for s in cfg[stage] for k in keys]
    for k, s in jobs:
        path = out / f"{stage}_{s}_{k}"
        if not all(path.with_suffix(ext).exists() for ext in [".json", ".pt", ".npy"]):
            q.put((k, s))
    pool = [ctx.Process(target=worker, args=(i, q, stage)) for i in range(4)]
    for p in pool:
        q.put(None)
        p.start()
    for p in pool:
        p.join()
    assert all(p.exitcode == 0 for p in pool)
    for k, s in jobs:
        result(k, s)


def locked(M):
    lock = json.load(open("selection.json"))
    if lock != select(M):
        raise ValueError("锁参与验证结果、矩阵或配置不一致")
    return lock


if __name__ == "__main__":
    M = manifest()
    mode = sys.argv[1]
    if mode in ["val", "all"]:
        launch(M, "val")
    if mode in ["lock", "all"]:
        lock = select(M)
        if Path("selection.json").exists():
            locked(M)
        else:
            with open("validation.csv", "w") as f:
                w = csv.DictWriter(f, fieldnames=lock["rows"][0])
                w.writeheader()
                w.writerows(lock["rows"])
            with open("selection.json", "x") as f:
                json.dump(lock, f, indent=2)
        print(lock["choices"], lock["champion"], flush=True)
    if mode in ["test", "all"]:
        lock = locked(M)
        launch({j: M[n] for j, n in lock["choices"].items()}, "test")
