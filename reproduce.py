"""Rebuild the study's primary simulator and road comparisons from the cited sources."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Keep native worker pools small when the training subprocess imports SciPy.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "simulator"))
import benchmark
import cohort
from fetch import download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["simulator", "road"])
    args = parser.parse_args()
    experiment = root / "experiment"
    if args.stage == "simulator":
        manifest = json.loads((root / "simulator/source_manifest.json").read_text())
        for record in manifest:
            download(record)
        cohort.main()
        cohort.main(7200, 10500, "transfer_")
        benchmark.main(3, "tree")
        benchmark.main(3, "tree", transfer=True)
        subprocess.run([sys.executable, str(experiment / "fit.py")], check=True)
        subprocess.run(["node", str(experiment / "evaluate.cjs"), "99.9"], check=True)
        subprocess.run(["node", str(experiment / "compare.cjs")], check=True)
    else:
        if not (root / "simulator/windows.csv.gz").is_file():
            parser.error("Run the simulator stage first to build the training windows.")
        for filename in ["source.py", "roadstudy.py"]:
            subprocess.run([sys.executable, str(experiment / "road" / filename)], check=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
