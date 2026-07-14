"""PyTorch checkpoint -> ONNX, then check the ONNX actually agrees.

python export/to_onnx.py --ckpt runs/baseline/best.pt --config configs/default.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config          # noqa: E402
from src.models import load_checkpoint      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="artifacts/model.onnx")
    ap.add_argument("--dynamic-batch", action="store_true",
                    help="Leave batch dynamic. Do NOT use this if you are going on to TFLite.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    model.eval()
    size = ckpt.get("image_size", cfg.data.image_size)
    dummy = torch.randn(1, 3, size, size)

    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}} if args.dynamic_batch else None

    torch.onnx.export(
        model, dummy, out,
        input_names=["input"], output_names=["logits"],
        opset_version=cfg.export.opset,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(out))
    print(f"wrote {out} (opset {cfg.export.opset}, input 1x3x{size}x{size})")

    # The part people skip. A successful export is not a correct export.
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]
    diff = float(np.abs(torch_out - onnx_out).max())
    print(f"max |torch - onnx| = {diff:.2e} (tolerance {cfg.export.tolerance:.0e})")
    if diff > cfg.export.tolerance:
        raise SystemExit(
            "ONNX output does not match PyTorch. Usual causes: model was not in "
            "eval() mode, or forward() has data-dependent control flow that got "
            "traced away. Do not ship this."
        )

    meta = out.with_suffix(".json")
    meta.write_text(str({
        "classes": ckpt["classes"], "image_size": size,
        "mean": ckpt.get("mean", cfg.data.mean), "std": ckpt.get("std", cfg.data.std),
    }).replace("'", '"'))
    print(f"wrote {meta}")


if __name__ == "__main__":
    main()
