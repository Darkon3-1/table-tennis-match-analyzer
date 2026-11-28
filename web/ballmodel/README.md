# Ball detector (trained on this computer)

The classical `pipeline/ball.py` finds the ball by motion and colour and loses it often (about half the frames on
club footage). This folder trains a small YOLO11s detector for the ball, used by `ball.py --detector model` and
switched on from **People → Ball tracking model** (`/admin/ballmodel`). Everything stays on this computer.

## Steps

1. **Auto-labels** – `autolabel.py <data/ballmodel/auto|club> --videos-from tutorials|club|<video>`
   The generic YOLO11m (`models/yolo11m-1280.onnx`, COCO "sports ball", on the AMD GPU via DirectML) marks balls in
   short windows of each video; windows with a moving ball are preferred (tutorials are mostly talk). Detections are
   size/shape filtered, linked over neighbouring frames, gaps filled where frame differencing confirms a moving blob.
   Faint or uncertain spots are recorded as `maybe` and blurred out at training time. Videos are only read.
   Phone videos: frames up to ~2200 px are run as full-resolution 1280 tiles (a squeezed phone frame makes the ball
   ~6 px and the teacher misses it); the rotation flag is honoured.
2. **Checking** (`/admin/ballmodel/review`) – fix marks; a separate **evaluation set** of checked club frames is
   never trained on. Random-moment club frames (`"pool": true` rows) are only used once checked.
3. **Training** – `train.py data/ballmodel` (button on the page): builds 320 px crops with the ball scaled to
   14 px, drops auto marks that are room fixtures (the same spot at >= 40 % of separate moments on a fixed camera,
   e.g. a round wall sign) or not ball-coloured (green/red rackets), caps at 6,000 frames spread over the videos,
   trains on the CPU (~7 min per 1,000 frames per round; 40 rounds, early stop), exports
   `data/ballmodel/models/ball-<date>.onnx` (1280 px input tiles for the GPU) + `.pt` + `.json`.
   Progress: `data/ballmodel/train/status.json`; a `train/stop` file ends it after the current batch.
4. **Evaluation** – `evaluate.py data/ballmodel`: the whole ball step (detection + tracking) with each detector on
   windows around the evaluation frames; found / false alarms / ms per frame → `data/ballmodel/eval.json`.
5. **Use** – `data/ballmodel/active.json` `{"on": true, "model": ...}` (the page's switch); `app/worker.py` then adds
   `--detector model --model <onnx>` to the ball step. Off = the classical detector.

## Training on an AMD graphics card (ROCm)

- `train.py --device auto` (the default, also used by the page's button) trains on the graphics card when PyTorch can
  use it, else on the processor. The comparison at the end runs in the main environment (ONNX Runtime).
- On Windows with an AMD card, a separate environment `web/.venv-rocm` with AMD's PyTorch for ROCm is used
  (`pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-gfx1031]" torchvision`, then
  `ultralytics onnx opencv-python`; replace `gfx1031` with your card's target).
- `train.find_gpu()` skips the processor's built-in graphics and runs a small test on the card first.
- Settings for these builds:
  - `MIOPEN_FIND_MODE=FAST`;
  - full precision (`amp=False`);
  - the validation step's NMS runs on the processor (`cpu_nms_on_gpu`).
- One training round on about 6,000 pictures takes about 80 s on an RX 6750 XT, against about 7 minutes on the
  processor.
