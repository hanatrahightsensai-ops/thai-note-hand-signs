"""
Combine the hand-shape AI with the position rule. The AI only checks the hand
SHAPE; WHERE the hands must be for each note is decided here, in code.

The shape model only sees finger positions relative to the wrist, so it knows the
hand's shape but not where it is. Each note has an allowed hand-height range
(NOTE_HEIGHT_ZONES below). A note can only win if the hands are inside its range.
"""

from __future__ import annotations

from dataclasses import dataclass

import config

# ----------------------------------------------------------------------------
# Position rule: allowed hand height for each note.
#
# Unit: how far the centre of the hands is ABOVE the shoulder line, in shoulder
# widths (+ = higher, - = lower). This is measured against the person's own body,
# so it doesn't depend on how tall they are or how far from the camera they stand.
#   about -1.0 = navel   -0.5 = chest   0 = shoulders   +0.4 = mouth
#   about +0.8 = eyes    +1.0 and up = above the head
#
# Values were measured from the training videos (5th-95th percentile of each
# note's hand height, widened by 0.15) by handshape/train_handshape.py.
# Edit them here to make a note stricter or looser; ranges may overlap, the
# hand-shape AI then picks between the notes that fit.
NOTE_HEIGHT_ZONES: dict[str, tuple[float, float]] = {
    "do":      (-0.87, -0.29),  # navel to chest
    "re":      (-0.69,  0.13),  # chest to shoulders
    "mi":      (-0.66,  0.20),  # chest to shoulders
    "fa":      (-0.23,  0.57),  # shoulders to mouth
    "sol":     (-0.13,  0.72),  # shoulders to eyes
    "la":      ( 0.45,  1.06),  # mouth to just above the head
    "ti":      ( 0.37,  1.19),  # mouth to above the head
    "do_high": ( 0.61,  1.53),  # eyes to well above the head
}
# ----------------------------------------------------------------------------

# Named body zones for the display (shoulder widths above the shoulder line).
# These are labels for the person watching; the note decision uses NOTE_HEIGHT_ZONES.
ZONE_NAMES = [
    (-9.0, -1.15, "lower belly"),
    (-1.15, -0.75, "navel"),
    (-0.75, -0.2, "chest"),
    (-0.2, 0.25, "shoulder"),
    (0.25, 0.6, "mouth"),
    (0.6, 0.95, "eyes"),
    (0.95, 9.0, "above head"),
]


def zone_name(height: float | None) -> str:
    if height is None:
        return "unknown"
    for lo, hi, name in ZONE_NAMES:
        if lo <= height < hi:
            return name
    return "unknown"


@dataclass
class Decision:
    note: str | None  # None = hands are in no note's height range ("not a note")
    # Shape probability of `note` among the notes allowed at this height:
    # P(note | hand shape, hands at this height) = p(note) / allowed_mass.
    confidence: float
    shape_probs: dict[str, float]  # straight from the shape model
    allowed: list[str]  # notes whose height range contains the hands
    allowed_mass: float = 0.0  # sum of the shape model's probabilities over `allowed`

    @property
    def confident(self) -> bool:
        return (self.note is not None
                and self.allowed_mass >= config.LANDMARK_MIN_ALLOWED_MASS
                and self.confidence >= config.LANDMARK_MIN_CONFIDENCE)


def decide(shape_probs: dict[str, float], height: float | None,
           zones: dict[str, tuple[float, float]] = NOTE_HEIGHT_ZONES) -> Decision:
    """Pick the note: position decides which notes are possible, the shape AI picks among them.

    Notes that the position rule rules out can't be the answer, so their share of the
    shape model's probability is dropped and the rest is rescaled. Example: hands above
    the head, one hand read as Fa (impossible up there) and one as High Do -> High Do.
    To keep a random hand shape from being forced into a note, at least
    LANDMARK_MIN_ALLOWED_MASS of the shape model's original probability must be on
    the allowed notes.
    """
    if height is None:  # shoulders not visible: position unknown, so no note
        return Decision(None, 0.0, shape_probs, [])
    allowed = [lb for lb, (lo, hi) in zones.items() if lo <= height <= hi]
    if not allowed:
        return Decision(None, 0.0, shape_probs, [])
    note = max(allowed, key=lambda lb: shape_probs.get(lb, 0.0))
    mass = float(sum(shape_probs.get(lb, 0.0) for lb in allowed))
    conf = float(shape_probs.get(note, 0.0)) / mass if mass > 0 else 0.0
    return Decision(note, conf, shape_probs, allowed, mass)
