# Errors and what fixed them

Every entry here cost someone real hours. Search this file before you search
Stack Overflow. Format: the error message you will actually see, then the cause,
then the fix.

Add yours. See CONTRIBUTING.md.

---

## Environment

### `AttributeError: module 'numpy' has no attribute 'object'` (or `.int`, `.bool`, `.float`)

You have numpy 2.x. Something in the onnx2tf or tensorflow chain still calls the
aliases removed in numpy 1.24 and gone for good in 2.0. The error names numpy but
the cause is a transitive dependency that pip upgraded behind your back.

```bash
pip install "numpy==1.26.4" --force-reinstall
python -c "import numpy; print(numpy.__version__)"
```

Then check nothing pulled it back up: `pip list | grep -i numpy`. If you install
anything after this, re-check. This is why `requirements.txt` pins numpy first.

### `TypeError: Descriptors cannot not be created directly` / protobuf version mismatch

Full message mentions `_message.Message` and downgrading to 3.20.x. Two packages
in your environment were built against different protobuf major versions.

```bash
pip install "protobuf==3.20.3"
```

If that breaks something else, the two packages genuinely conflict and you need
separate environments for training and export. Do not fight it for three weeks.
Export is a one-off step; it is fine to run it in its own venv.

The `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` workaround that Google's error
message suggests does work, but it makes protobuf parsing roughly an order of
magnitude slower. Fine for a one-off export, bad inside a data loader.

### `ImportError: libGL.so.1: cannot open shared object file`

opencv on a headless machine (Kaggle, a server, a Docker image). Nothing to do
with your code.

```bash
pip uninstall opencv-python && pip install opencv-python-headless
```

### `RuntimeError: CUDA error: no kernel image is available for execution on the device`

Your torch build does not match the GPU. Common when you `pip install torch` on
Kaggle and it grabs a CPU or wrong-CUDA wheel. Check with:

```python
import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
```

On Kaggle, do not reinstall torch. The preinstalled one matches their drivers.
Install everything else around it.

---

## Training

### Loss goes to `nan` in the first few hundred steps

Check in this order:
1. AMP with a learning rate that is too high. Set `train.amp: false` and see if
   the nan goes away. If it does, lower the LR rather than leaving AMP off.
2. A label outside `[0, num_classes)`. `CrossEntropyLoss` will happily index out
   of range and produce garbage.
3. Normalising twice, once in the transform and once in the model.

### Validation accuracy is exactly `1 / num_classes` and will not move

The model is predicting one class. Usually your `mean`/`std` are wrong by enough
that every image looks the same after normalisation, or the head was replaced
after the optimiser was constructed, so you are optimising parameters that no
longer exist. Build the model, then the optimiser. Always in that order.

### Val accuracy is far higher than test accuracy on the same distribution

Check for duplicate or near-duplicate images across the splits. Phone-camera
datasets are full of burst shots that a random split scatters across train and
val, which leaks. A perceptual hash pass catches most of it:

```python
import imagehash
from PIL import Image
h = imagehash.phash(Image.open(path))   # compare with Hamming distance <= 5
```

Deduplicate before splitting, not after.

### `RuntimeError: DataLoader worker (pid N) is killed by signal: Bus error`

Shared memory exhausted. On Kaggle or in Docker, lower `num_workers` to 2, or
raise `--shm-size`. It is not your dataset.

---

## Export

### `torch.onnx.export` succeeds but ONNX outputs differ from PyTorch

Almost always one of:
- The model was not in `eval()` mode, so BatchNorm used batch statistics and
  Dropout was active during tracing.
- `forward()` branches on tensor values. Tracing bakes in whichever branch the
  dummy input happened to take.

`export/to_onnx.py` checks this for you and refuses to write a bad model. Keep
the check.

### onnx2tf fails with a shape or transpose error

In order of likelihood:
1. numpy 2.x. See the top of this file.
2. Opset above 13. onnx2tf 1.25 handles 13 reliably. Higher opsets fail in ways
   that do not mention the opset. Set `export.opset: 13`.
3. A dynamic batch axis. Export with a fixed batch of 1 for the TFLite path.

### Use onnx2tf, not onnx-tf

onnx-tf is effectively unmaintained and inserts a Transpose around every conv to
reconcile NCHW with NHWC. The model converts, runs, and is slow for no reason
visible in your code. If your Pi latency is several times worse than you expected
and everything looks correct, check which converter produced the file.

### INT8 model loses 30+ points of accuracy

Your calibration data is wrong, not your model. Either it was random noise, or it
was not preprocessed the same way as training input. Calibrate with 100 to 500
real images from the training distribution, normalised exactly as in training.
A correct INT8 conversion of a MobileNet-class model costs low single digits.

---

## Raspberry Pi

### `ImportError: No module named 'tflite_runtime'` on Pi 5 / Bookworm

`tflite-runtime` has no wheel for Python 3.11 on aarch64. Its replacement does:

```bash
pip install ai-edge-litert
```

The import path changes to `from ai_edge_litert.interpreter import Interpreter`.
`deploy/infer_pi.py` tries both.

### `error: externally-managed-environment` when pip installing on the Pi

Bookworm enforces PEP 668. Make a venv. Do not use `--break-system-packages` on a
Pi you care about.

```bash
python3 -m venv ~/.venvs/edge --system-site-packages
source ~/.venvs/edge/bin/activate
```

### Latency drifts upward over a long benchmark run

Thermal throttling. A bare Pi 5 under sustained inference will hit its limit in
a few minutes. Check `vcgencmd measure_temp` and `vcgencmd get_throttled` (any
nonzero value means it throttled). Report the temperature alongside the latency,
or get a heatsink and fan. Both are defensible. Silently reporting a throttled
number is not.

### Camera not detected with `libcamera`

Ribbon cable orientation. Contacts face the board. Also check `dtoverlay` in
`/boot/firmware/config.txt`, which moved from `/boot/config.txt` in Bookworm.
Half the tutorials online still point at the old path.
