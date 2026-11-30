"""
Thai music-note hand signs from a webcam:
  hand SHAPE from an AI (MediaPipe finger points -> model/handshape.joblib),
  hand POSITION from code (hands vs. the person's own shoulders,
  NOTE_HEIGHT_ZONES in note_logic.py).

    python main.py                 # default camera
    python main.py --camera 1      # another camera
    python main.py --selftest 100  # no window: process 100 frames, print, exit
    python main.py --no-sound      # start with the spoken note names off
    python main.py --no-wrong-sound  # start without the "not right yet" voice

Keys:  Q / Esc quit   M mirror   S steadying on/off   L landmarks on/off   V sound on/off
       W "not right yet" voice on/off

Sound: when a new note is confirmed, its name is said once (sounds/*.wav, made by
make_voices_neural.py or make_voices.py). Holding the sign doesn't repeat it; drop the
hands and sign again to hear it again. When the hands are up at a note's height but no
note is confirmed for 1.5 s, a voice says "not right yet" (sounds/wrong.wav), once per try.

The older whole-image Edge Impulse version is main_image.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np

import config
from common import CAM_H, CAM_W, DARK, GREEN, GREY, ORANGE, RED, WHITE, open_camera, text
from landmarks import LandmarkExtractor, draw as draw_landmarks, hand_features, hand_height
from note_logic import NOTE_HEIGHT_ZONES, Decision, decide, zone_name
from sound_player import NoteAnnouncer, SoundPlayer, WrongSignAnnouncer

APP = Path(__file__).resolve().parent
# Hands at or above this height (shoulder widths above the shoulders) count as trying a sign:
# the bottom of the lowest note's range (Do). Lower = hands resting, not a wrong sign.
MIN_ATTEMPT_HEIGHT = min(lo for lo, _ in NOTE_HEIGHT_ZONES.values())
SHAPE_MODEL = APP / "model" / "handshape.joblib"
WINDOW = "Thai Note Hand Signs - hand shape + position"
VIEW_H, PANEL_W = 720, 400


class Steadier:
    """Shows a note only after it has been the decision for most of the last `window_s` seconds."""

    def __init__(self, window_s: float = 0.5, share: float = 0.6):
        self.window_s, self.share = window_s, share
        self.hist: deque[tuple[float, str | None]] = deque()
        self.shown: str | None = None

    def update(self, t: float, note: str | None) -> tuple[str | None, bool]:
        self.hist.append((t, note))
        while self.hist and t - self.hist[0][0] > self.window_s:
            self.hist.popleft()
        top, n = Counter(nt for _, nt in self.hist).most_common(1)[0]
        if n / len(self.hist) >= self.share:
            self.shown = top
        return self.shown, self.shown != note

    def reset(self) -> None:
        self.hist.clear()
        self.shown = None


def load_shape_model():
    if not SHAPE_MODEL.is_file():
        raise FileNotFoundError(f"Hand-shape model missing: {SHAPE_MODEL}")
    bundle = joblib.load(SHAPE_MODEL)
    classes = [str(c) for c in bundle["classes"]]
    if sorted(classes) != sorted(config.LABELS):
        raise ValueError(f"handshape.joblib classes {classes} don't match config.LABELS {config.LABELS}")
    missing = set(classes) - set(NOTE_HEIGHT_ZONES)
    if missing:
        raise ValueError(f"NOTE_HEIGHT_ZONES in note_logic.py has no range for: {sorted(missing)}")
    return bundle["model"], classes


def draw_view(frame, lm, mirror, show_lm):
    if frame is None:
        view = np.full((VIEW_H, round(VIEW_H * CAM_W / CAM_H), 3), 20, np.uint8)
        text(view, "No camera image", (20, VIEW_H // 2), 1.0, RED, 2)
        return view
    img = frame.copy()
    if show_lm and lm is not None:
        draw_landmarks(img, lm)
    if mirror:
        img = cv2.flip(img, 1)
    s = VIEW_H / img.shape[0]
    view = cv2.resize(img, (round(img.shape[1] * s), VIEW_H), interpolation=cv2.INTER_LINEAR)
    text(view, "upper body + raised hands in view, face the camera", (12, VIEW_H - 14), 0.55, GREEN)
    return view


def draw_panel(dec: Decision | None, shown, changing, height, n_hands, status, status_color, fps, ms, steady,
               sound_on=False, wrong_on=False, wrong_hint=False):
    p = np.full((VIEW_H, PANEL_W, 3), DARK, np.uint8)
    text(p, "Thai note: hand shape + position", (16, 34), 0.65, GREY)
    name = config.DISPLAY_NAMES[shown] if shown else "--"
    text(p, name, (16, 115), 2.2, GREEN if shown else GREY, 4)
    conf = f"{dec.confidence * 100:.1f}%" if dec is not None and dec.note else "--"
    text(p, f"Confidence (notes allowed here): {conf}", (16, 158), 0.55, WHITE)
    s, scale = f"Status: {status}", 0.62
    while scale > 0.4 and cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > PANEL_W - 24:
        scale -= 0.02  # long status: smaller font so it fits the panel
    text(p, s, (16, 190), scale, status_color, 2)
    hs = f"{height:+.2f}" if height is not None else "--"
    text(p, f"Hand height: {zone_name(height)} ({hs})   hands: {n_hands}", (16, 222), 0.55, WHITE)
    text(p, f"FPS: {fps:4.1f}   landmarks+AI: {ms:.0f} ms", (16, 250), 0.55, WHITE)

    text(p, "hand-shape AI          position ok?", (16, 282), 0.5, GREY)
    y0, bar_h, gap = 292, 30, 14
    for i, lb in enumerate(config.DISPLAY_ORDER):
        y = y0 + i * (bar_h + gap)
        v = dec.shape_probs.get(lb, 0.0) if dec is not None else 0.0
        ok = dec is not None and lb in dec.allowed
        is_pick = dec is not None and lb == dec.note
        text(p, config.DISPLAY_NAMES[lb], (16, y + 21), 0.58, WHITE if is_pick else GREY)
        bx, bw = 100, PANEL_W - 100 - 120
        cv2.rectangle(p, (bx, y), (bx + bw, y + bar_h), (60, 60, 60), -1)
        color = (GREEN if v >= config.LANDMARK_MIN_CONFIDENCE else ORANGE) if is_pick else (120, 120, 120)
        cv2.rectangle(p, (bx, y), (bx + round(bw * v), y + bar_h), color, -1)
        text(p, f"{v * 100:5.1f}%", (bx + bw + 6, y + 21), 0.5, WHITE)
        text(p, "yes" if ok else "no", (bx + bw + 74, y + 21), 0.5, GREEN if ok else (90, 90, 90))
    if wrong_hint:
        text(p, "Not right yet - try again", (16, VIEW_H - 70), 0.62, ORANGE, 2)
    text(p, f"steady {'ON' if steady else 'off'}  sound {'ON' if sound_on else 'off'}  "
            f"wrong-voice {'ON' if wrong_on else 'off'}", (16, VIEW_H - 42), 0.5, GREY)
    text(p, "Q quit M mirror S steady L landmarks V sound W wrong", (16, VIEW_H - 16), 0.45, GREY)
    return p


def run(args) -> int:
    try:
        shape_model, classes = load_shape_model()
        ext = LandmarkExtractor(video_mode=True)
    except Exception as e:
        print(f"Model error: {e}", file=sys.stderr)
        return 2
    print(f"Loaded {SHAPE_MODEL.name} + MediaPipe hand/pose; position rule from note_logic.py")
    cam = open_camera(args.camera)
    if cam is None:
        print("No webcam could be opened (in use by another program?). Try --camera 1.", file=sys.stderr)
        return 3

    mirror, steady, show_lm = args.mirror, True, True
    steadier = Steadier()
    sound_on = args.sound
    player = SoundPlayer() if sound_on else None
    announcer = NoteAnnouncer(min_gap_s=0.4)
    wrong_on = args.wrong_sound
    wrong_announcer = WrongSignAnnouncer()
    wrong_hint_until = 0.0  # show "Not right yet" on screen until this time
    fps, last, t0 = 0.0, time.perf_counter(), time.perf_counter()
    frames, tally = 0, Counter()
    if not args.selftest:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            loop_start = time.perf_counter()
            frame = cam.read()
            lm = dec = None
            height, n_hands, ms, shown, changing = None, 0, 0.0, None, False
            if frame is None:
                status, status_color = "camera lost - reconnecting", RED
                steadier.reset()
            else:
                try:
                    a = time.perf_counter()
                    lm = ext(frame, int((loop_start - t0) * 1000))
                    n_hands = len(lm.hands)
                    height = hand_height(lm)
                    if lm.hands:
                        probs = shape_model.predict_proba(np.stack([hand_features(h) for h in lm.hands])).mean(0)
                        dec = decide(dict(zip(classes, map(float, probs))), height)
                    ms = (time.perf_counter() - a) * 1000
                    note = dec.note if dec is not None and dec.confident else None
                    shown, changing = steadier.update(loop_start, note) if steady else (note, False)
                    if not lm.hands:
                        status, status_color = "no hands found", ORANGE
                    elif height is None:
                        status, status_color = "step back: shoulders not in view", ORANGE
                    elif changing:
                        status, status_color = "changing...", ORANGE
                    elif shown:
                        status, status_color = "detected", GREEN
                    elif dec is not None and dec.note is None:
                        status, status_color = "hand position fits no note", ORANGE
                    elif dec is not None and dec.allowed_mass < config.LANDMARK_MIN_ALLOWED_MASS:
                        status, status_color = "hand shape doesn't match this height", ORANGE
                    else:
                        status, status_color = f"uncertain (<{config.LANDMARK_MIN_CONFIDENCE:.0%})", ORANGE
                except Exception as e:
                    status, status_color = f"error: {type(e).__name__}", RED
                    print(f"processing error: {e}", file=sys.stderr)
                    steadier.reset()
                    shown = None

            # Say the note once when the confirmed note (from the model, via the steadier)
            # changes. The announcer runs even with sound off, so switching sound on while
            # holding a sign doesn't suddenly say it.
            say = announcer.update(shown, loop_start)
            if say and sound_on and player is not None:
                player.play(say)

            # "Not right yet": hands up where a note can be (shoulders in view) but no note
            # confirmed for a while. Uses only the real detection results of this frame.
            attempting = n_hands > 0 and height is not None and height >= MIN_ATTEMPT_HEIGHT
            if wrong_announcer.update(attempting, shown is not None, loop_start):
                wrong_hint_until = loop_start + 2.0
                if wrong_on and sound_on and player is not None:
                    player.play("wrong")

            now = time.perf_counter()
            dt, last = now - last, now
            if dt > 0:
                fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt

            if args.selftest:
                if frame is not None:
                    frames += 1
                    tally[shown or status] += 1
                if frames >= args.selftest or (frames == 0 and now - loop_start > 10):
                    break
            else:
                canvas = np.hstack([draw_view(frame, lm, mirror, show_lm),
                                    draw_panel(dec, shown, changing, height, n_hands, status,
                                               status_color, fps, ms, steady, sound_on, wrong_on,
                                               loop_start < wrong_hint_until)])
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mirror = not mirror
                if key == ord("s"):
                    steady = not steady
                    steadier.reset()
                if key == ord("l"):
                    show_lm = not show_lm
                if key == ord("w"):
                    wrong_on = not wrong_on
                if key == ord("v"):
                    sound_on = not sound_on
                    if sound_on and player is None:
                        player = SoundPlayer()
                    if not sound_on and player is not None:
                        player.stop()
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            spare = 1 / args.max_fps - (time.perf_counter() - loop_start)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        ext.close()
        cv2.destroyAllWindows()

    if args.selftest:
        if frames == 0:
            print("selftest: camera returned no frames", file=sys.stderr)
            return 3
        print(f"selftest: {frames} frames, {fps:.1f} FPS, last landmarks+AI {ms:.0f} ms")
        print("per frame: " + ", ".join(f"{k} {v}" for k, v in tally.most_common()))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--max-fps", type=float, default=30)
    p.add_argument("--no-mirror", dest="mirror", action="store_false")
    p.add_argument("--no-sound", dest="sound", action="store_false", help="start with note sounds off (V toggles)")
    p.add_argument("--no-wrong-sound", dest="wrong_sound", action="store_false",
                   help="start without the 'not right yet' voice (W toggles)")
    p.add_argument("--selftest", type=int, default=0, metavar="N")
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
