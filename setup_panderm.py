"""One-time fetch of the precise PanDerm source code used during Experiment 12."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "vendor" / "PanDerm"
COMMIT = "fd7a80748ba7fc3e203fed88f909f4689d0d6f24"

if not (DIR / ".git").exists():
    if DIR.exists() and any(DIR.iterdir()):
        raise RuntimeError(f"Folder sudah berisi file tak dikenal: {DIR}")
    subprocess.run(["git", "clone", "https://github.com/SiyuanYan1/PanDerm.git", str(DIR)], check=True)
subprocess.run(["git", "-C", str(DIR), "fetch", "origin", COMMIT], check=True)
subprocess.run(["git", "-C", str(DIR), "checkout", "--detach", COMMIT], check=True)
actual = subprocess.check_output(["git", "-C", str(DIR), "rev-parse", "HEAD"], text=True).strip()
assert actual == COMMIT
print("Source PanDerm siap:", actual)
