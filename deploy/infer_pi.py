"""Single-image inference on the Pi. No torch, no tensorflow, just the runtime.

python deploy/infer_pi.py --model model_float32.tflite --image test.jpg --meta model.json
"""
import argparse
import json

import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # older Pi images
    from tflite_runtime.interpreter import Interpreter


def load_meta(path):
    with open(path) as f:
        return json.load(f)


def preprocess(path, size, mean, std):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return x[None, ...]          # 1, H, W, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--threads", type=int, default=4)   # Pi 5 has 4 cores
    args = ap.parse_args()

    meta = load_meta(args.meta)
    itp = Interpreter(model_path=args.model, num_threads=args.threads)
    itp.allocate_tensors()
    inp, out = itp.get_input_details()[0], itp.get_output_details()[0]

    x = preprocess(args.image, meta["image_size"], meta["mean"], meta["std"])

    # INT8 models expect quantised input. Skipping this gives you confident garbage.
    if inp["dtype"] == np.int8:
        scale, zero = inp["quantization"]
        x = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
    else:
        x = x.astype(inp["dtype"])

    itp.set_tensor(inp["index"], x)
    itp.invoke()
    logits = itp.get_tensor(out["index"])[0].astype(np.float32)
    if out["dtype"] == np.int8:
        scale, zero = out["quantization"]
        logits = (logits - zero) * scale

    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    order = probs.argsort()[::-1]
    for i in order:
        print(f"{meta['classes'][i]:<20s} {probs[i]:.4f}")


if __name__ == "__main__":
    main()
