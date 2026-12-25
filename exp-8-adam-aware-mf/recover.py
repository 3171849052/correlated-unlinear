"""Resume locked jobs with the fused FP32 coefficient in diagnostics only."""

from pipeline import *
import inspect


def worker(gpu, q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import train

    train.t.set_default_dtype(train.t.float32)
    src = inspect.getsource(train.run)
    old = "decomp = 0.999 * decomp + 0.001 *"
    new = "decomp = 0.999 * decomp + (1.0 - float(np.float32(0.999))) *"
    assert src.count(old) == 1
    exec(src.replace(old, new), vars(train))
    while (job := q.get()) is not None:
        train.run(*job, "test")
        print("recovered", job, flush=True)


if __name__ == "__main__":
    M = manifest()
    lock = locked(M)
    keys = list(dict.fromkeys(M[n] for n in lock["choices"].values()))
    jobs = [
        (k, s)
        for s in cfg["test"]
        for k in keys
        if not (out / f"test_{s}_{k}.json").exists()
    ]
    if len(sys.argv) > 1:
        jobs = [(k, s) for k, s in jobs if k == M["4_1"] and str(s) in sys.argv[2:]]
        devices = [int(sys.argv[1])]
    else:
        devices = [2, 1, 3, 0][: min(4, len(jobs))]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for job in jobs:
        q.put(job)
    pool = [ctx.Process(target=worker, args=(i, q)) for i in devices]
    for p in pool:
        q.put(None)
        p.start()
    for p in pool:
        p.join()
    assert all(p.exitcode == 0 for p in pool)
