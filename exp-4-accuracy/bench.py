import multiprocessing as mp


def run(*args):
    from train import bench

    bench(*args)


if __name__ == "__main__":
    jobs = []
    for gpu, n, sizes in [
        (0, 1, [512, 256, 128]),
        (1, 2, [512, 256, 128]),
        (2, 3, [256, 128]),
        (3, 1, [128, 256, 512]),
    ]:
        b = mp.Barrier(n)
        for _ in range(n):
            p = mp.Process(target=run, args=(gpu, b, sizes))
            p.start()
            jobs.append(p)
    for p in jobs:
        p.join()
