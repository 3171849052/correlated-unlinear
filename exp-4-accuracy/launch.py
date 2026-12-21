import multiprocessing as mp, json, csv, time, traceback, hashlib, sys, subprocess, gc, queue
from pathlib import Path
from itertools import product

out = Path("out")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def worker(gpu, q, r):
    import train

    train.t.cuda.set_device(gpu)
    while (job := q.get()) is not None:
        try:
            start = time.time()
            hits, status = train.run(job)
            gc.collect()
            r.put((job, hits, status, time.time() - start, gpu))
        except Exception:
            r.put((job, [], traceback.format_exc(), 0, gpu))
            break


def write(name, header, rows):
    p = out / name
    with p.with_suffix(".tmp").open("w") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
    p.with_suffix(".tmp").replace(p)


db = {}


def export(search):
    rows = []
    for j, (h, status, sec, gpu) in db.items():
        if (j[-1] == 42) != search:
            continue
        if search:
            rows.append(
                [
                    *j,
                    *h,
                    *[""] * (3 - len(h)),
                    *[100 * x / 6000 for x in h],
                    *[""] * (3 - len(h)),
                    status,
                    sec,
                    gpu,
                ]
            )
        else:
            for e, x in enumerate(h, 1):
                rows.append([*j, e, e * 235, x, 7600, 100 * x / 7600, status])
    if search:
        write(
            "search.csv",
            "method lr C delta seed hit1 hit2 hit3 val1 val2 val3 status seconds gpu",
            rows,
        )
    else:
        write(
            "runs.csv",
            "method lr C delta seed epoch step hits total accuracy status",
            rows,
        )


def batch(jobs):
    todo = [j for j in dict.fromkeys(jobs) if j not in db]
    if not todo:
        return
    print("queue", len(todo), flush=True)
    for j in todo:
        q.put(j)
    for _ in todo:
        while True:
            try:
                j, h, s, sec, gpu = r.get(timeout=30)
                break
            except queue.Empty:
                if not all(p.is_alive() for p in workers):
                    raise RuntimeError("worker died")
        row = [j, h, s, sec, gpu]
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        if s not in ("ok", "diverged"):
            raise RuntimeError(s)
        db[j] = row[1:]
        export(j[-1] == 42)
        if s != "ok" and j[-1] != 42:
            raise RuntimeError(row)
        print("finished", len(db), row, flush=True)


if __name__ == "__main__":
    log = out / "history.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            j, h, s, sec, gpu = json.loads(line)
            if s in ("ok", "diverged"):
                db[tuple(j)] = [h, s, sec, gpu]
    q, r = mp.Queue(), mp.Queue()
    workers = [mp.Process(target=worker, args=(i, q, r), daemon=True) for i in range(4)]
    for p in workers:
        p.start()
    rates = [1e-5, 3e-5, 1e-4, 3e-4, 0.001]
    batch(
        (m, l, c, None, 42)
        for m in "ABC"
        for l, c in product(
            rates, [None] if m == "A" else [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
        )
    )
    from adaptive import schedule

    schedule(db, batch, rates)
    for p in workers:
        q.put(None)
    for p in workers:
        p.join()
    subprocess.run([sys.executable, "report.py"], check=True)
