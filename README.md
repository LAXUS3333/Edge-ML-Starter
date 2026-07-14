# edge-ml-starter

A working baseline for image classification thesis projects that have to end up
running on a Raspberry Pi. Train on Kaggle or Colab, export to ONNX, convert to
TFLite, run on the Pi, and get a latency number you can put in a table.

Built at CUET (Dept. of ETE) because every October a new batch loses two or three
weeks to dependency conflicts and broken export scripts instead of to their actual
research question.

**Start here:** [`ERRORS.md`](ERRORS.md). If you are stuck, the answer is more
likely in there than in this README.

## What this gives you

- A pinned environment that actually resolves (`requirements.txt`)
- A config-driven train/eval loop with checkpointing and a confusion matrix
- Optional knowledge distillation (teacher to student), off by default
- `PyTorch -> ONNX -> TFLite` export that has been run end to end
- A Pi-side inference script that reports per-image latency, not throughput
- A log of every error we hit and what fixed it

## What this is not

Not a framework. Not a paper. Not optimised. It is a floor to stand on so you
can start doing your own work on day one instead of day twenty.

## Quickstart

```bash
git clone https://github.com/laxus3333/edge-ml-starter.git
cd edge-ml-starter
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
```

Point the config at your data, then:

```bash
python -m src.train --config configs/default.yaml
python -m src.eval  --config configs/default.yaml --ckpt runs/baseline/best.pt
```

Your dataset must be in `ImageFolder` layout:

```
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

### Export and deploy

```bash
python export/to_onnx.py  --ckpt runs/baseline/best.pt --config configs/default.yaml
python export/to_tflite.py --onnx artifacts/model.onnx --calib data/val
```

Copy `artifacts/model_float32.tflite` and `deploy/` to the Pi, then:

```bash
pip install -r deploy/requirements-pi.txt
python deploy/benchmark.py --model model_float32.tflite --images sample/ --warmup 20 --runs 200
```

See [`docs/pi_setup.md`](docs/pi_setup.md) for the Pi 5 side.

## Verify the export before you trust it

An ONNX or TFLite export can succeed loudly and be wrong quietly. `to_onnx.py`
and `to_tflite.py` both compare their output against the PyTorch logits on a real
batch and fail if the max absolute difference exceeds the tolerance in the config.
Do not remove this check because it is annoying. It is annoying because it works.

## Contributing

If you fix something, add it to `ERRORS.md`. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT. Use it, fork it, put it in your thesis. A citation is nice but not required.
