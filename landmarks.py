"""
MediaPipe hand + body landmarks, and the two numbers the note logic needs:

- hand_features(): hand SHAPE only. 21 points relative to the wrist, scaled by
  palm size, left hands mirrored to look like right hands. Where the hand is in
  the image, or how big, is removed, so the shape model can't learn position.
- hand_height(): hand HEIGHT relative to the person's own body: how far the
  hands are above the shoulder line, in shoulder widths. Independent of the
  person's height and distance to the camera.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from common import quiet_native_logs

MP_DIR = Path(__file__).resolve().parent / "model" / "mediapipe"
HAND_MODEL = MP_DIR / "hand_landmarker.task"
POSE_MODEL = MP_DIR / "pose_landmarker_full.task"

# Pose landmark indices (MediaPipe Pose, 33 points)
NOSE, L_EYE, R_EYE, MOUTH_L, MOUTH_R = 0, 2, 5, 9, 10
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
# Hand landmark indices used for palm size
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


@dataclass
class Hand:
    points: np.ndarray  # (21, 3) pixel x, pixel y, z (relative depth, MediaPipe units)
    is_left: bool  # as labeled by MediaPipe
    score: float

    @property
    def center(self) -> np.ndarray:
        return self.points[:, :2].mean(axis=0)


@dataclass
class Body:
    points: np.ndarray  # (33, 3) pixel x, pixel y, visibility

    def xy(self, i: int) -> np.ndarray:
        return self.points[i, :2]

    @property
    def shoulder_mid(self) -> np.ndarray:
        return (self.xy(L_SHOULDER) + self.xy(R_SHOULDER)) / 2

    @property
    def shoulder_width(self) -> float:
        return float(np.linalg.norm(self.xy(L_SHOULDER) - self.xy(R_SHOULDER)))


@dataclass
class Landmarks:
    hands: list[Hand] = field(default_factory=list)
    body: Body | None = None
    size: tuple[int, int] = (0, 0)  # frame width, height

    def shoulders_visible(self, min_visibility: float = 0.5) -> bool:
        """Both shoulders really in the picture (not guessed from off-screen)."""
        if self.body is None:
            return False
        w, h = self.size
        for i in (L_SHOULDER, R_SHOULDER):
            x, y, vis = self.body.points[i]
            if vis < min_visibility or not (0 <= x < w and 0 <= y < h):
                return False
        return True


def _hand_landmarker(mode, confidence: float, tracking: float = 0.4):
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mode, num_hands=2,
        min_hand_detection_confidence=confidence, min_hand_presence_confidence=confidence,
        min_tracking_confidence=tracking))


def _hands_from(result, w: int, h: int, x0: float = 0.0, y0: float = 0.0, scale: float = 1.0) -> list[Hand]:
    """MediaPipe hand result (normalised to a w x h image) -> Hands in the caller's pixels.
    (x0, y0, scale) map a crop back: original = crop_pixel / scale + (x0, y0)."""
    out = []
    for lms, hd in zip(result.hand_landmarks, result.handedness):
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32)
        pts[:, :2] = pts[:, :2] / scale + (x0, y0)
        pts[:, 2] /= scale
        out.append(Hand(pts, hd[0].category_name == "Left", float(hd[0].score)))
    return out


def _mp_image(bgr: np.ndarray) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class LandmarkExtractor:
    """Runs MediaPipe HandLandmarker (2 hands) and PoseLandmarker on BGR frames.

    Finding hands is the weak spot (small hands when you stand back, hands above
    the head), so:
      1. hands are detected with a low threshold (`hand_confidence`, 0.2; MediaPipe's
         default is 0.5). In video mode a found hand is then tracked frame to frame.
      2. if fewer than 2 hands are found, a zoomed crop around each wrist that the body
         model found is searched too, but only for wrists raised to where a note can be
         (`crop_min_height` shoulder widths above the shoulder line; the lowest note,
         Do, starts at -0.87). Hands hanging at your sides cost nothing extra.
    Frames shorter than `min_height` are enlarged first (webcam 480 -> 720).

    Speed: the hand and body models run at the same time in two threads (MediaPipe
    releases Python's lock while it works), and so do the two wrist crops, each with
    its own detector. Measured on webcam frames: hands + body 44 -> 31 ms, two crops
    25 -> 15 ms.
    """

    def __init__(self, video_mode: bool = False, hand_confidence: float = 0.2, wrist_crops: bool = True,
                 crop_min_height: float = -1.0, min_height: int = 720):
        for f in (HAND_MODEL, POSE_MODEL):
            if not f.is_file():
                raise FileNotFoundError(f"MediaPipe model missing: {f}")
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        self.video_mode = video_mode
        self.min_height = min_height
        self.crop_min_height = crop_min_height
        with quiet_native_logs():
            self.hands = _hand_landmarker(mode, hand_confidence)
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
                running_mode=mode, num_poses=1))
            # One crop detector per wrist (a detector must not be used by two threads at
            # once). They work on single images, independent of video tracking.
            self.crop_detectors = ([_hand_landmarker(vision.RunningMode.IMAGE, 0.3) for _ in range(2)]
                                   if wrist_crops else [])
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mediapipe")
        self._last_ts = -1
        self._quiet_frames = 3  # the first frames print one-time warnings
        self._quiet_crops = 2   # so does each crop detector's first use

    def __call__(self, bgr: np.ndarray, timestamp_ms: int | None = None) -> Landmarks:
        if self._quiet_frames > 0:
            self._quiet_frames -= 1
            with quiet_native_logs():
                return self._detect(bgr, timestamp_ms)
        return self._detect(bgr, timestamp_ms)

    def _detect(self, bgr: np.ndarray, timestamp_ms: int | None) -> Landmarks:
        h0, w0 = bgr.shape[:2]
        s = max(1.0, self.min_height / h0)
        img = cv2.resize(bgr, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_LINEAR) if s > 1 else bgr
        h, w = img.shape[:2]
        image = _mp_image(img)
        if self.video_mode:
            ts = int(timestamp_ms if timestamp_ms is not None else self._last_ts + 33)
            ts = max(ts, self._last_ts + 1)
            self._last_ts = ts
            fh = self._pool.submit(self.hands.detect_for_video, image, ts)
            fp = self._pool.submit(self.pose.detect_for_video, image, ts)
        else:
            fh = self._pool.submit(self.hands.detect, image)
            fp = self._pool.submit(self.pose.detect, image)
        hr, pr = fh.result(), fp.result()

        out = Landmarks(size=(w, h))
        out.hands = _hands_from(hr, w, h)
        if pr.pose_landmarks:
            pts = np.array([[p.x * w, p.y * h, p.visibility] for p in pr.pose_landmarks[0]], np.float32)
            out.body = Body(pts)

        if self.crop_detectors and len(out.hands) < 2:
            out.hands += self._wrist_crop_hands(img, out)

        if s > 1:  # back to the caller's frame size
            for hd in out.hands:
                hd.points /= s
            if out.body is not None:
                out.body.points[:, :2] /= s
            out.size = (w0, h0)
        return out

    def _wrist_crop_hands(self, img: np.ndarray, lm: Landmarks, out_size: int = 256) -> list[Hand]:
        """Look for a hand in a zoomed crop just past each raised wrist (elbow -> wrist direction)."""
        if not lm.shoulders_visible():  # no shoulders = no position = no note anyway
            return []
        b = lm.body.points
        sw = lm.body.shoulder_width
        jobs = []  # (crop image, x0, y0, scale, size)
        for wi, ei in ((L_WRIST, L_ELBOW), (R_WRIST, R_ELBOW)):
            if b[wi, 2] < 0.2:  # wrist not seen by the body model
                continue
            if sw < 1 or (lm.body.shoulder_mid[1] - b[wi, 1]) / sw < self.crop_min_height:
                continue  # hand hanging lower than any note
            wrist, elbow = b[wi, :2], b[ei, :2]
            size = max(48.0, 1.3 * float(np.linalg.norm(wrist - elbow)))
            centre = wrist + 0.45 * (wrist - elbow)
            if any(np.linalg.norm(hd.center - centre) < 0.5 * size for hd in lm.hands):
                continue  # a hand is already there
            S = int(size)
            x0, y0 = int(centre[0] - size / 2), int(centre[1] - size / 2)
            padded = cv2.copyMakeBorder(img, S, S, S, S, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            crop = padded[y0 + S:y0 + 2 * S, x0 + S:x0 + 2 * S]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
            jobs.append((_mp_image(crop), x0, y0, out_size / S, size))
        if not jobs:
            return []

        def run():
            futures = [self._pool.submit(det.detect, job[0]) for det, job in zip(self.crop_detectors, jobs)]
            return [f.result() for f in futures]

        if self._quiet_crops > 0:
            self._quiet_crops -= 1
            with quiet_native_logs():
                results = run()
        else:
            results = run()

        found: list[Hand] = []
        for result, (_, x0, y0, scale, size) in zip(results, jobs):
            for hd in _hands_from(result, out_size, out_size, x0, y0, scale):
                if not any(np.linalg.norm(hd.center - o.center) < 0.3 * size for o in lm.hands + found):
                    found.append(hd)
        return found

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with quiet_native_logs():
            for d in (self.hands, self.pose, *self.crop_detectors):
                d.close()


def hand_features(hand: Hand) -> np.ndarray:
    """63 numbers describing hand shape only (position and size removed)."""
    p = hand.points.astype(np.float32).copy()
    p -= p[WRIST]
    palm = (np.linalg.norm(p[INDEX_MCP, :2]) + np.linalg.norm(p[MIDDLE_MCP, :2])
            + np.linalg.norm(p[PINKY_MCP, :2])) / 3
    p /= max(palm, 1e-6)
    if hand.is_left:
        p[:, 0] *= -1  # mirror so left and right hands share one shape model
    return p.reshape(-1)


def hand_height(lm: Landmarks) -> float | None:
    """Height of the hands above the shoulder line, in shoulder widths (+ = higher).

    Uses the finger landmarks when hands were found, otherwise the body's wrists.
    Returns None when the shoulders aren't clearly in the picture: then the
    reference line would be a guess and the height meaningless.
    """
    if not lm.shoulders_visible():
        return None
    sw = lm.body.shoulder_width
    if sw < 1:
        return None
    if lm.hands:
        y = float(np.mean([hd.center[1] for hd in lm.hands]))
    else:
        b = lm.body
        if min(b.points[L_WRIST, 2], b.points[R_WRIST, 2]) < 0.3:
            return None
        y = float((b.points[L_WRIST, 1] + b.points[R_WRIST, 1]) / 2)
    return (float(lm.body.shoulder_mid[1]) - y) / sw


def draw(bgr: np.ndarray, lm: Landmarks) -> None:
    """Draw hand skeletons (green) and the shoulder line (yellow) onto bgr in place."""
    for hd in lm.hands:
        pts = hd.points[:, :2].astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(bgr, tuple(pts[a]), tuple(pts[b]), (80, 220, 80), 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(bgr, (int(x), int(y)), 3, (40, 40, 230), -1, cv2.LINE_AA)
    if lm.shoulders_visible():
        l, r = lm.body.xy(L_SHOULDER).astype(int), lm.body.xy(R_SHOULDER).astype(int)
        cv2.line(bgr, tuple(l), tuple(r), (0, 220, 255), 2, cv2.LINE_AA)
