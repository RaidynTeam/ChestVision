"""Install verified ChestVision checkpoints and optional local demo examples."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.demo_assets import DUAL, DUAL_HASH, EXAMPLES, RAW, deploy_config
from core.runtime import verify_checkpoint
from scripts.acquire_montgomery import acquire_examples
from scripts.setup_models import setup as setup_models
from scripts.setup_sam import setup as setup_sam

REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "RaidynTeam/ChestVision")
RELEASE = "v1.0.0"


def setup_dual(local_file=None):
    if DUAL.is_file():
        return verify_checkpoint(DUAL, DUAL_HASH)
    DUAL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DUAL.parent) as directory:
        candidate = Path(directory) / DUAL.name
        if local_file is None:
            subprocess.run(
                ["gh", "release", "download", RELEASE, "--repo", REPOSITORY, "--pattern",
                 DUAL.name, "--dir", directory], check=True,
            )
        else:
            verify_checkpoint(local_file, DUAL_HASH)
            shutil.copyfile(local_file, candidate)
        digest = verify_checkpoint(candidate, DUAL_HASH)
        candidate.replace(DUAL)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-file", type=Path,
                        help="Install an authorized local copy of the exact custom checkpoint.")
    parser.add_argument("--models-only", action="store_true",
                        help="Install models without downloading Montgomery images or masks.")
    args = parser.parse_args()
    deploy_config()
    print("Custom detector SHA-256:", setup_dual(args.checkpoint_file), flush=True)
    setup_models(include_examples=False)
    setup_sam()
    if not args.models_only:
        acquire_examples(RAW, EXAMPLES)
        print("Four Montgomery demo cases and their paired masks are ready.", flush=True)


if __name__ == "__main__":
    main()
