"""Exercise selection and plotting on synthetic counts in an isolated directory."""

import tempfile, os, runpy, math
from pathlib import Path
import launch, adaptive

root = Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    Path("out").mkdir()

    def batch(jobs):
        for j in jobs:
            m, l, c, d, seed = j
            hits = int(
                5300
                - 100 * abs(math.log10(l / 0.0001))
                - 60 * abs(math.log10((c or 1) / 0.3))
                - 20 * abs(math.log10((d or 0.01) / 0.01))
            )
            launch.db[j] = [[hits - 30, hits - 10, hits + seed], "ok", 0, 0]
        launch.export(seed == 42)

    adaptive.schedule(launch.db, batch, [1e-5, 3e-5, 1e-4, 3e-4, 0.001])
    runpy.run_path(str(root / "report.py"))
    assert len(list(Path("out/figures").glob("*"))) == 10
    print("smoke passed")
