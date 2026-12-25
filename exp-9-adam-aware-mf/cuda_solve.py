import matrix as m, sys, time
from pathlib import Path


def setup():
    m.init(633)
    for n in ["I", "H", "V", "S", "G", "base", "C0"]:
        setattr(m, n, getattr(m, n).cuda())


if __name__ == "__main__":
    setup()
    if sys.argv[1] == "bench":
        m.cfg["steps"] = [80]
        start = time.time()
        c, meta = m.opt("B1.2", m.C0)
        print(time.time() - start, meta)
    else:
        for chain in sys.argv[1:]:
            c = m.C0
            for name in chain.split(","):
                m.t.cuda.reset_peak_memory_stats()
                c = m.produce(name, c).cuda()
