"""Launch an isolated desktop MiniLM smoke test or SciFact development run."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "src"))
from guarded_lattice_pruning._minilm_desktop import cache_root, verify
from guarded_lattice_pruning._minilm_offline import deny_network, environment


def worker(base, report, scifact):
    deny_network()
    verify(base / "encoder", dataset=False)
    audit = verify(base / "scifact", dataset=True)["text_audit"] if scifact else {}
    from guarded_lattice_pruning._minilm_experiment import run

    run(base, report, scifact, HERE.with_name("_minilm_reload.py"), text_audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", required=True, action="store_true",
                        help="run locally for development only, without formal acceptance")
    parser.add_argument("--scifact", action="store_true",
                        help="evaluate all 50 conditions on the staged SciFact inputs")
    args = parser.parse_args()
    if any(k in os.environ for k in ("GLP_FRAMEWORK_PROFILE", "GLP_FRAMEWORK_INVENTORY")):
        parser.error("keep desktop development separate from a framework review")
    base = cache_root()
    if not (base / "encoder").is_dir() or (args.scifact and not (base / "scifact").is_dir()):
        parser.error("run tools/prepare_minilm.py" + (" --scifact" if args.scifact else "") + " first")
    mode = "scifact" if args.scifact else "smoke"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = base / f"{mode}-{stamp}.json"
    print(f"GLP-25 desktop development only. Aggregate report: {report}", flush=True)
    os.umask(0o077)
    with TemporaryDirectory(dir=base) as tmp:
        # A fresh isolated interpreter receives no inherited token, cache or proxy settings.
        cmd = [sys.executable, "-I", "-B", str(HERE), "_worker", str(base), str(report), mode]
        status = subprocess.run(cmd, cwd=tmp, env=environment(Path(tmp)), stdin=subprocess.DEVNULL,
                                timeout=24 * 3600, check=False)
        if status.returncode:
            raise SystemExit("Desktop run incomplete. See the first error above.")
    print(f"PASS {mode}. Aggregate report: {report}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_worker" and sys.flags.isolated:
        worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "scifact")
    else:
        main()
