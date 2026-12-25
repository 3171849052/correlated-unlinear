import shutil, subprocess, hashlib, json, sys
from pathlib import Path

cfg = json.load(open("protocol.json"))
for p in ["split.npz", "base12.npz", "base633.npz"]:
    f = Path(p)
    old = Path("../exp-9-adam-aware-mf") / p
    if not f.exists() and old.exists():
        shutil.copyfile(old, f)
    if not f.exists():
        command = (
            ["-c", "import train; train.split()"]
            if p == "split.npz"
            else ["-c", f"from base import solve;solve({p[4:-4]})"]
        )
        subprocess.run([sys.executable, *command], check=True)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == cfg["inputs"][p], p
