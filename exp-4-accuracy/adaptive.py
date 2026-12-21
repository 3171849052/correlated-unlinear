import math, json, hashlib, csv
from pathlib import Path
from itertools import product

out = Path("out")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def evidence(values, x):
    top = values[x]
    keys = sorted(values)
    i = keys.index(x)
    result = []
    for side in [keys[:i][::-1], keys[i + 1 :]]:
        ys = [values[k] for k in side]
        if None in ys[:2]:
            status = "unconfirmed-divergence"
        elif len(ys) >= 2 and min(ys[:2]) <= top - 18:
            status = "turn"
        elif len(ys) >= 3 and ys[2] is None:
            status = "unconfirmed-divergence"
        elif len(ys) >= 3:
            status = "plateau"
        elif (
            not side
            and len(keys) >= 4
            and all(
                v is not None and v >= top - 18
                for v in [values[k] for k in (keys[:4] if i == 0 else keys[-4:])]
            )
        ):
            status = "plateau"
        else:
            status = "extend"
        result.append(status)
    return result


def schedule(db, batch, rates):
    selected = out / "selected.json"

    def score(j):
        return db[j][0][-1] if db[j][1] == "ok" else None

    def rank(j):
        return (-score(j), j[1], j[2] or 0, j[3] or 0)

    def tune(groups):
        states = {}
        for m, d in groups:
            cs = [None] if m == "A" else [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
            if m == "D":
                cs = [0.1, 1.0, 10.0, 100.0]
                x = base / d
                while x > max(cs) * 10:
                    cs.append(max(cs) * 10)
                while x < min(cs) / 10:
                    cs.append(min(cs) / 10)
                cs = sorted(set(roundsig(v) for v in cs + [x]))
            states[m, d] = [list(rates), cs, False]
        winners = {}
        while states:
            batch(
                (m, l, c, d, 42)
                for (m, d), (ls, cs, _) in states.items()
                for l, c in product(ls, cs)
            )
            for (m, d), (ls, cs, fine) in list(states.items()):
                jobs = [(m, l, c, d, 42) for l, c in product(ls, cs)]
                ok = [j for j in jobs if score(j) != None]
                best = min(ok, key=rank)
                extend = []
                record = dict(best=best, hits=score(best), fine=fine)
                for axis, grid in enumerate([ls, cs], 1):
                    if grid == [None]:
                        continue
                    vals = {
                        v: max((score(j) for j in ok if j[axis] == v), default=None)
                        for v in grid
                    }
                    signs = evidence(vals, best[axis])
                    record[str(axis)] = [vals, signs]
                    factor = 10 if m == "D" and axis == 2 else 3
                    for side, status in enumerate(signs):
                        if status == "extend":
                            extend.append(
                                (
                                    grid,
                                    roundsig(
                                        max(grid) * factor
                                        if side
                                        else min(grid) / factor
                                    ),
                                )
                            )
                with (out / "directions.jsonl").open("a") as f:
                    print(json.dumps(record), file=f)
                if extend:
                    for grid, x in extend:
                        grid.append(x)
                        grid.sort()
                elif not fine:
                    for axis, grid in enumerate([ls, cs], 1):
                        if grid == [None]:
                            continue
                        i = grid.index(best[axis])
                        near = grid[max(0, i - 1) : i] + grid[i + 1 : i + 2]
                        grid.extend(roundsig(math.sqrt(v * best[axis])) for v in near)
                        grid.sort()
                    states[m, d][2] = True
                else:
                    winners[m, d] = best
                    del states[m, d]
        return list(winners.values())

    def roundsig(v):
        return float(f"{v:.12g}")

    if not selected.exists():
        abc = sorted(tune([(m, None) for m in "ABC"]))
        base = abc[2][2]
        ds = [10.0**i for i in range(-8, 1)]
        main = tune([("D", d) for d in ds])
        candidates = main.copy()
        while True:
            winner = min(candidates, key=rank)
            vals = {j[3]: score(j) for j in candidates}
            signs = evidence(vals, winner[3])
            extra = []
            for side, status in enumerate(signs):
                if status == "extend" and winner[3] == (
                    max(vals) if side else min(vals)
                ):
                    extra.append(
                        ("D", roundsig(max(vals) * 10 if side else min(vals) / 10))
                    )
            if not extra:
                break
            candidates += tune(extra)
        if winner not in main:
            main.append(winner)
        frozen = abc + sorted(main, key=lambda j: j[3])
        stops = {}
        for line in (out / "directions.jsonl").read_text().splitlines():
            rec = json.loads(line)
            m, _, _, d, _ = rec["best"]
            stops[m, d] = " ".join(
                name + "=" + ",".join(rec[k][1])
                for k, name in [("1", "lr"), ("2", "C")]
                if k in rec
            )
        path = out / "search.csv"
        with path.open() as f:
            records = list(csv.DictReader(f))
        for row in records:
            row["stop_reason"] = stops[
                row["method"], float(row["delta"]) if row["delta"] else None
            ]
        with path.with_suffix(".tmp").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        path.with_suffix(".tmp").replace(path)
        save(
            selected,
            dict(
                configs=frozen,
                primary=winner,
                validation_hits=[score(j) for j in frozen],
                delta_profile=vals,
                delta_sides=signs,
                search_hash=digest(out / "search.csv"),
                rule="max epoch 3 hits, min lr, C, delta",
                formal_runs=5 * len(frozen),
            ),
        )
    cfg = json.loads(selected.read_text())
    assert digest(out / "search.csv") == cfg["search_hash"]
    batch((*j[:4], seed) for seed in range(43, 48) for j in cfg["configs"])
