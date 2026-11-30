"""Webcam, drawing and log helpers shared by main.py, main_image.py and capture.py."""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager

import cv2
import numpy as np

CAM_W, CAM_H = 640, 480

GREEN = (80, 200, 80)
ORANGE = (0, 165, 255)
RED = (60, 60, 230)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
DARK = (35, 35, 35)


class Camera:
    """Webcam that reconnects by itself if the device drops out."""

    def __init__(self, index: int):
        self.index = index
        self.cap: cv2.VideoCapture | None = None
        self._next_retry = 0.0

    def open(self) -> bool:
        self.release()
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame, no lag build-up
        ok, _ = cap.read()
        if not ok:
            cap.release()
            return False
        self.cap = cap
        return True

    def read(self) -> np.ndarray | None:
        if self.cap is None:
            if time.monotonic() >= self._next_retry:
                self._next_retry = time.monotonic() + 1.0
                self.open()
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.release()
            return None
        return frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def open_camera(index: int) -> Camera | None:
    cam = Camera(index)
    if cam.open():
        return cam
    print(f"Could not open camera {index}.", file=sys.stderr)
    for other in range(0, 4):
        if other != index:
            cam = Camera(other)
            if cam.open():
                print(f"Using camera {other} instead.", file=sys.stderr)
                return cam
    return None


@contextmanager
def quiet_native_logs():
    """Hide the INFO/WARNING lines MediaPipe and LiteRT print from C++ while models load and
    run their first frames (they write straight to the process's stderr, so Python can't
    filter them). Python errors still show: stderr is restored before any traceback prints.
    Set THAI_NOTE_DEBUG_LOGS=1 to see everything."""
    if os.environ.get("THAI_NOTE_DEBUG_LOGS") == "1":
        yield
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except (OSError, ValueError):  # no real stderr (e.g. some IDE consoles): nothing to hide
        yield
        return
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def text(img, s, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
