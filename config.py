"""
Settings taken from the Edge Impulse project "Ai_Music" (ID 1173515), impulse #1.
Every value here was read from Edge Impulse or from the exported model, not guessed:

- LABELS: the learn block's class names, in the order of the model's 8 outputs
  (Edge Impulse sorts them alphabetically).
- INPUT_SIZE / resize mode: the impulse's image input block is 160x160, "squash"
  (the whole frame is resized to a square, no cropping).
- Pixel scaling: the image DSP block (RGB) gives the model values pixel / 255 in
  [0, 1], interleaved R,G,B. Checked against the exported features (min 0, max 1).
- TRAIN_ASPECT: every training image was a portrait phone video frame, 9:16.
  A landscape webcam frame is cropped to 9:16 before squashing, so the person
  gets the same proportions the model was trained on.
- MIN_CONFIDENCE: the learn block's "minimumConfidenceRating" (0.6).
"""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
# v2 (2026-11-25): retrained with do-sol reshot in the gray room. Test 86.0% in Edge Impulse.
# v1 (first model, 77.7%) is kept as ei-ai_music-transfer-learning-tensorflow-lite-float32-model.lite.
DEFAULT_MODEL = MODEL_DIR / "ei-ai_music-float32-v2.lite"

LABELS = ["do", "do_high", "fa", "la", "mi", "re", "sol", "ti"]

# How each model label is shown in the window. Display only; the model labels are unchanged.
DISPLAY_NAMES = {
    "do": "Do",
    "re": "Re",
    "mi": "Mi",
    "fa": "Fa",
    "sol": "Sol",
    "la": "La",
    "ti": "Ti",
    "do_high": "High Do",
}
# Musical order for the bar chart.
DISPLAY_ORDER = ["do", "re", "mi", "fa", "sol", "la", "ti", "do_high"]

INPUT_SIZE = (160, 160)  # width, height
TRAIN_ASPECT = 9 / 16  # width / height of the training frames
MIN_CONFIDENCE = 0.6

# ---- App settings below are choices for the webcam app, not from Edge Impulse ----

# Width/height of the green box (the part of the webcam image sent to the model).
# 9/16 matches the training images exactly. A wider box gives more room to move
# but the model sees proportions it wasn't trained on. Estimated on the test set
# (images padded sideways): 9:16 81%, 3:4 75%, 1:1 70%, full 4:3 frame 52%.
# Change it live with the [ and ] keys. Default 9:16 = same accuracy as in training.
BOX_ASPECT = TRAIN_ASPECT
BOX_ASPECT_STEPS = [9 / 16, 2 / 3, 3 / 4, 1.0, 4 / 3]

# Framing guide zones inside the green box (fraction of its height), read off a
# sample of training images: the top of the head is 5-35% down, the feet 80-100%.
# Framing matters a lot: on the test set, waist-up framing drops accuracy from
# 82.6% to 32.6%, chest-up to 14%. Toggle the guide with G.
GUIDE_HEAD = (0.05, 0.35)
GUIDE_FEET = (0.80, 1.00)

# Steadying the shown note (see stabilizer.py). Larger = calmer but slower to react.
# Chosen by streaming the test images through the app (each 0.1 s, in video order):
# 0.3/0.25 gave 97.7% correct while a sign is held (raw per-frame 84.1%,
# 0.6/0.5 88.6%) and reacts to a new sign in about 0.45 s.
SMOOTH_WINDOW_S = 0.3  # average the model's probabilities over this many seconds
HOLD_S = 0.25  # a new note must stay on top this long before it is shown

# ---- Current app (main.py): hand-shape AI + position rule (note_logic.py) ----
# A note is shown when, among the notes allowed at the hands' height, the shape
# model gives it at least LANDMARK_MIN_CONFIDENCE, and at least
# LANDMARK_MIN_ALLOWED_MASS of the model's total probability is on allowed notes.
# Measured on the held-out test frames (380):
#   raw probability >= 0.4 (before)            86.6% correct, 1.1% wrong, High Do 43%
#   among allowed >= 0.4, no mass minimum      89.7% correct, 1.8% wrong, High Do 83%
#   among allowed >= 0.4, mass >= 0.05 (now)   88.9% correct, 1.1% wrong, High Do 73%
#     (all other notes unchanged)
LANDMARK_MIN_CONFIDENCE = 0.4
LANDMARK_MIN_ALLOWED_MASS = 0.05

# "Not right yet" voice (sounds/wrong.wav, main.py). Said when the hands are up at a note
# height but no note is confirmed for WRONG_HOLD_S seconds (longer than the moment between
# two signs). Once per attempt; again after a note or WRONG_REARM_S with hands down;
# at most once every WRONG_COOLDOWN_S. Key W turns it on/off.
WRONG_HOLD_S = 1.5
WRONG_COOLDOWN_S = 5.0
WRONG_REARM_S = 0.5
