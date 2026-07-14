# Raspberry Pi 5 setup

Tested on Raspberry Pi OS Bookworm (64-bit), Python 3.11, Pi 5 8GB.

## 1. System

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y python3-venv python3-dev libatlas-base-dev
```

`libatlas-base-dev` is what numpy links against for BLAS. Without it, numpy falls
back to a reference implementation and your preprocessing becomes a bigger cost
than your model.

## 2. Environment

Bookworm enforces PEP 668, so system pip is blocked. Use a venv.

```bash
python3 -m venv ~/.venvs/edge
source ~/.venvs/edge/bin/activate
pip install --upgrade pip
pip install -r deploy/requirements-pi.txt
```

Add the activate line to `~/.bashrc` if you will be SSHing in repeatedly and are
tired of forgetting.

## 3. Copy your model over

From your training machine:

```bash
scp artifacts/model_float32.tflite artifacts/model.json pi@raspberrypi.local:~/edge/
```

## 4. Run

```bash
python deploy/infer_pi.py --model model_float32.tflite --meta model.json --image test.jpg
python deploy/benchmark.py --model model_float32.tflite --meta model.json --images sample/
```

## 5. Before you report a latency number

- Run at least 20 warmup iterations. The first inference includes lazy graph
  setup and is several times slower than steady state.
- Check throttling: `vcgencmd get_throttled` should return `throttled=0x0`. Any
  other value means the number you just measured is not the number you think.
- Report median and p95, and state the thread count. A four-thread number is not
  comparable to a one-thread number, and papers routinely omit this.
- State what the measurement includes. Model invoke only, or capture to decision?
  These differ by a lot and readers cannot tell which you meant.

## Power and thermals

A Pi 5 under sustained inference draws enough that an underpowered supply causes
undervoltage throttling that looks exactly like a performance bug. Use the
official 27W supply. Check `dmesg | grep -i voltage` if timings look strange.
