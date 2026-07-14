"""ONNX -> TFLite via onnx2tf, with optional INT8 quantisation.

python export/to_tflite.py --onnx artifacts/model.onnx --calib data/val

onnx2tf handles the NCHW to NHWC transpose properly. onnx-tf does not, and will
leave you with a model full of Transpose ops that ruin Pi latency. This is the
single most useful thing in this repo.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


def build_calib(calib_dir, size, mean, std, n=200, out="artifacts/calib.npy"):
    """INT8 needs real images. Random noise gives you a model that runs and is wrong."""
    from PIL import Image
    files = [p for p in Path(calib_dir).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise SystemExit(f"No images found under {calib_dir}")
    rng = np.random.default_rng(0)
    files = list(rng.permutation(files))[:n]
    arr = []
    for f in files:
        img = Image.open(f).convert("RGB").resize((size, size))
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        arr.append(x)
    data = np.stack(arr)          # N, H, W, C  (onnx2tf wants NHWC here)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, data)
    print(f"calibration set: {data.shape} from {len(files)} images -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--calib", help="directory of images for INT8 calibration")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--mean", type=float, nargs=3, default=[0.485, 0.456, 0.406])
    ap.add_argument("--std", type=float, nargs=3, default=[0.229, 0.224, 0.225])
    args = ap.parse_args()

    cmd = ["onnx2tf", "-i", args.onnx, "-o", args.outdir, "-osd"]
    if args.calib:
        npy = build_calib(args.calib, args.size, args.mean, args.std)
        cmd += ["-oiqt", "-qcind", "input", npy, "0.0", "1.0"]

    print("running:", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(
            "onnx2tf failed. Check ERRORS.md first. In order of likelihood: numpy>=2 "
            "is installed, opset is above 13, or the ONNX has a dynamic batch axis."
        )

    produced = sorted(Path(args.outdir).glob("*.tflite"))
    if not produced:
        raise SystemExit(f"onnx2tf returned 0 but produced no .tflite in {args.outdir}")
    for p in produced:
        print(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB")
    print("\nCheck accuracy of the tflite file on your test set before reporting it. "
          "INT8 usually costs 1-3 points. If it costs 30, your calibration set is wrong.")


if __name__ == "__main__":
    sys.exit(main())
