"""Single entry point.  python run_all.py [--quick]"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["01_get_data.py", "02_explore.py", "03_train.py", "04_analysis.py"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="reduced run (a few minutes); writes to results/quick/")
    args = p.parse_args()
    for step in STEPS:
        cmd = [sys.executable, str(ROOT / "scripts" / step)]
        if args.quick and step != "01_get_data.py":
            cmd.append("--quick")
        print(f"\n=== {step} ===", flush=True)
        subprocess.run(cmd, check=True)
    print("\nDone. Outputs are in", ROOT / "results" / ("quick" if args.quick else "full"))


if __name__ == "__main__":
    main()
