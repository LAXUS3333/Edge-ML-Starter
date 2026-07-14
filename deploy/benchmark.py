"""Latency on the Pi. Reports the number your thesis table needs.

python deploy/benchmark.py --model model_float32.tflite --meta model.json \
    --images sample/ --warmup 20 --runs 200

Report the median and p95, not the mean. One thermal-throttle spike drags the
mean and tells the reader nothing about typical behaviour.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter


def read_temp():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    return int(p.read_text()) / 1000.0 if p.exists() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    meta = json.load(open(args.meta))
    size = meta["image_size"]
    files = [p for p in Path(args.images).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not files:
        raise SystemExit(f"No images under {args.images}")

    itp = Interpreter(model_path=args.model, num_threads=args.threads)
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]

    batch = []
    for f in files[: max(args.runs, 1)]:
        img = Image.open(f).convert("RGB").resize((size, size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
        x = x[None, ...]
        if inp["dtype"] == np.int8:
            scale, zero = inp["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
        batch.append(x.astype(inp["dtype"]))

    print(f"temp before: {read_temp():.1f} C")
    for i in range(args.warmup):
        itp.set_tensor(inp["index"], batch[i % len(batch)])
        itp.invoke()

    times = []
    for i in range(args.runs):
        x = batch[i % len(batch)]
        t0 = time.perf_counter()
        itp.set_tensor(inp["index"], x)
        itp.invoke()
        itp.get_tensor(out["index"])
        times.append((time.perf_counter() - t0) * 1000.0)

    t = np.array(times)
    print(f"temp after:  {read_temp():.1f} C")
    print(f"model:   {Path(args.model).name}  ({Path(args.model).stat().st_size / 1e6:.2f} MB)")
    print(f"threads: {args.threads}   runs: {args.runs}   warmup: {args.warmup}")
    print(f"median:  {np.median(t):.2f} ms")
    print(f"mean:    {t.mean():.2f} ms  (sd {t.std():.2f})")
    print(f"p95:     {np.percentile(t, 95):.2f} ms")
    print(f"min/max: {t.min():.2f} / {t.max():.2f} ms")
    print(f"fps at median: {1000.0 / np.median(t):.1f}")
    print("\nThis is model inference only. It excludes camera capture, resize, and "
          "any postprocessing. Say so in your paper, or the number is misleading.")


if __name__ == "__main__":
    main()
