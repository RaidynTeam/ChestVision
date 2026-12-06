"""Install the pinned original Meta SAM repository and verify the ViT-B weights."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.contracts import ROOT
from core.runtime import verify_checkpoint

REVISION = "6fdee8f2727f4506cfbbe553e23b895e27956588"
CHECKPOINT = ROOT / "models/sam/sam_vit_b_01ec64.pth"
SAM_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
SAM_SOURCE = ROOT / "third_party/segment-anything"
OFFICIAL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
MIRROR = ("https://huggingface.co/ybelkada/segment-anything/resolve/"
          "78a4e09693626d9d18d61db7f7f747c63611f033/checkpoints/sam_vit_b_01ec64.pth")


def verify_source():
    result = subprocess.check_output(["git", "-C", str(SAM_SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if result != REVISION:
        raise ValueError(f"SAM source revision {result} differs from {REVISION}")


def setup():
    if not SAM_SOURCE.exists():
        SAM_SOURCE.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(["git", "clone", "--filter=blob:none",
                        "https://github.com/facebookresearch/segment-anything", str(SAM_SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SAM_SOURCE), "checkout", "--detach", REVISION], check=True)
    verify_source()
    if not CHECKPOINT.exists():
        CHECKPOINT.parent.mkdir(exist_ok=True, parents=True)
        for label, url in (("meta", OFFICIAL), ("mirror", MIRROR)):
            temporary = CHECKPOINT.with_suffix(f".pth.{label}.part")
            try:
                subprocess.run(["curl.exe", "-fsSL", "--connect-timeout", "18", "--max-time", "480",
                                "--retry", "1", "--continue-at", "-", url, "-o", str(temporary)], check=True)
                verify_checkpoint(temporary, SAM_SHA256)
            except (subprocess.CalledProcessError, ValueError):
                continue
            temporary.replace(CHECKPOINT)
            break
    print(verify_checkpoint(CHECKPOINT, SAM_SHA256))


if __name__ == "__main__":
    setup()
