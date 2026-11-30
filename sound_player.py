"""
Say the note name when a new note is confirmed, and "not right yet" (sounds/wrong.wav)
when a sign is held but matches no note (WrongSignAnnouncer, below).

- SoundPlayer plays sounds/<label>.wav (made by make_voices.py) without blocking,
  with winsound (built into Python on Windows). Missing files give ONE warning in
  the console; the program keeps running silently.
- NoteAnnouncer decides WHEN to play, from the confirmed note of each frame:
  once when the confirmed note changes to a new note; not again while the same
  note is held; again after the hands drop (no note) and the sign is made again;
  and never two sounds less than min_gap_s apart (a note that arrives too soon is
  played as soon as the gap has passed, if it is still being shown).

    python sound_player.py      # play all 8 sounds in order, to check them
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import config

SOUNDS_DIR = Path(__file__).resolve().parent / "sounds"

try:
    import winsound
except ImportError:  # not Windows
    winsound = None


class SoundPlayer:
    def __init__(self, sounds_dir: Path = SOUNDS_DIR, labels: list[str] = config.LABELS,
                 extras: tuple[str, ...] = ("wrong",)):
        self.files = {lb: Path(sounds_dir) / f"{lb}.wav" for lb in labels}
        # Other sounds (sounds/wrong.wav: "not right yet"). Optional: a missing one gets its
        # own single warning when it is first needed.
        self.extra_files = {name: Path(sounds_dir) / f"{name}.wav" for name in extras}
        self._extra_warned: set[str] = set()
        self._warned = False
        if winsound is None:
            self._warn("sound: winsound is only available on Windows; running without sound")
        else:
            missing = [f.name for f in self.files.values() if not f.is_file()]
            if missing:
                self._warn(f"sound: missing {', '.join(missing)} in {sounds_dir}. "
                           "Make them with: .venv\\Scripts\\python.exe make_voices_neural.py")

    def _warn(self, msg: str) -> None:
        if not self._warned:
            print(msg, file=sys.stderr)
            self._warned = True

    def play(self, label: str) -> bool:
        """Start playing the note's sound and return at once. False if it can't be played."""
        if label in self.extra_files:
            return self._play_extra(label)
        f = self.files.get(label)
        if winsound is None or f is None or not f.is_file():
            self._warn(f"sound: no sound file for '{label}'")
            return False
        try:
            winsound.PlaySound(str(f), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            return True
        except RuntimeError as e:  # e.g. no audio device
            self._warn(f"sound: could not play {f.name}: {e}")
            return False

    def _play_extra(self, name: str) -> bool:
        f = self.extra_files[name]
        if winsound is None or not f.is_file():
            if name not in self._extra_warned:
                self._extra_warned.add(name)
                print(f"sound: missing {f.name} in {f.parent}. Make it with: "
                      ".venv\\Scripts\\python.exe make_voices_neural.py --only-wrong", file=sys.stderr)
            return False
        try:
            winsound.PlaySound(str(f), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            return True
        except RuntimeError as e:
            if name not in self._extra_warned:
                self._extra_warned.add(name)
                print(f"sound: could not play {f.name}: {e}", file=sys.stderr)
            return False

    def stop(self) -> None:
        if winsound is not None:
            winsound.PlaySound(None, 0)


class NoteAnnouncer:
    """Decides when to say a note. Feed it the confirmed note (or None) every frame."""

    def __init__(self, min_gap_s: float = 0.4):
        self.min_gap_s = min_gap_s
        self._said: str | None = None  # note already announced for the current sign
        self._last_time = float("-inf")

    def update(self, note: str | None, now: float) -> str | None:
        """Returns the note to say now, or None."""
        if note is None:  # hands dropped / nothing confirmed: the next sign is new again
            self._said = None
            return None
        if note == self._said:  # still holding the same sign
            return None
        if now - self._last_time < self.min_gap_s:  # too soon after the last sound: wait
            return None
        self._said, self._last_time = note, now
        return note


class WrongSignAnnouncer:
    """Decides when to say "not right yet" (sounds/wrong.wav). Feed it every frame:

    attempting: the hands are up where a note can be (shoulders and hands in view);
    has_note:   a note is confirmed (the app's real, steadied result).

    It says it once when an attempt has gone on for hold_s seconds without any note (so
    the short in-between moment while you change from one sign to another doesn't count).
    It won't say it again for the same attempt; it re-arms after a note is confirmed or
    the hands have been down for rearm_s seconds, and never speaks more than once per
    cooldown_s seconds.
    """

    def __init__(self, hold_s: float = config.WRONG_HOLD_S, cooldown_s: float = config.WRONG_COOLDOWN_S,
                 rearm_s: float = config.WRONG_REARM_S):
        self.hold_s, self.cooldown_s, self.rearm_s = hold_s, cooldown_s, rearm_s
        self._armed = True
        self._wrong_since: float | None = None
        self._rest_since: float | None = None
        self._last = float("-inf")

    def update(self, attempting: bool, has_note: bool, now: float) -> bool:
        """True = say it now."""
        if has_note:
            self._wrong_since = self._rest_since = None
            self._armed = True
            return False
        if not attempting:
            self._wrong_since = None
            if self._rest_since is None:
                self._rest_since = now
            if now - self._rest_since >= self.rearm_s:
                self._armed = True
            return False
        self._rest_since = None
        if self._wrong_since is None:
            self._wrong_since = now
        if self._armed and now - self._wrong_since >= self.hold_s and now - self._last >= self.cooldown_s:
            self._armed = False
            self._last = now
            return True
        return False


def main() -> int:
    """Play all 8 sounds in scale order, then the wrong-sign voice, so you can listen to them."""
    player = SoundPlayer()
    for lb in config.DISPLAY_ORDER:
        print(f"{config.DISPLAY_NAMES[lb]:<8} {player.files[lb].name}", flush=True)
        player.play(lb)
        time.sleep(0.9)
    print(f"{'Wrong':<8} {player.extra_files['wrong'].name}", flush=True)
    if player.play("wrong"):
        time.sleep(1.5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
