"""
Air Canvas / Virtual Painter
============================

Draw in the air with your index finger in front of a webcam.

The pen works like a real pen with a clutch: moving your finger only moves the
cursor. Ink is laid down *only* while you actively "press" the pen down, so
separate letters never get joined by a stray travel line.

Gestures (single hand):
  * Index finger extended ................ PEN UP  - hover / reposition
  * ... + pinch thumb to index tip ....... PEN DOWN - draw
    (or bring the index tip close to the middle-finger base)
  * Index + middle extended, held together CIRCULAR ERASER
  * Anything else ........................ IDLE

Releasing the pinch lifts the pen: the previous point is dropped, so the next
pinch starts a brand new stroke.

The strokes live on their own canvas layer (a plain BGR numpy array) which is
composited over the mirrored camera feed every frame, so the webcam image is
never painted on directly.

Uses the classic MediaPipe Solutions API (mp.solutions.hands) on purpose:
the newer mp.tasks runner initialises a Metal/GPU delegate on macOS which
crashes in many local Python builds.

Performance notes (measured on Apple Silicon, 1280x720)
-------------------------------------------------------
The loop is built so that the per-frame budget stays under one 30 Hz slot:

  * Camera reads run on a background thread (`FrameGrabber`). A blocking
    `cap.read()` costs a full sensor interval, and paying that inline serialises
    capture latency with processing. Only the newest frame is kept.
  * The RGB buffer handed to `hands.process()` is pre-scaled to
    `INFERENCE_WIDTH` (default 640) into reused buffers, so no per-frame
    allocation and no full-resolution colour conversion happens on the hot path.
  * Compositing is premultiplied-alpha blending done in place over the inked
    bounding box - no threshold, no bitwise_and/or, no full-frame copy. It is
    ~2.7x faster than the old chain *and* removes the dark outline the binary
    mask used to leave around antialiased strokes.
  * The HUD blends only its own strips (header / status bar) instead of copying
    and alpha-blending the whole frame twice per frame.
  * Landmark maths uses plain tuples and `math.hypot`, and squared distances
    where only a comparison is needed, so no scratch NumPy arrays are built.

A live FPS read-out sits in the status bar (green >= 30, amber >= 20, red
below) and the session average is printed on exit.

Keys:
  q / ESC  quit           c  clear canvas        s  save canvas as PNG
  [ / ]    eraser radius  h  toggle help overlay f  toggle FPS-only HUD
"""

import argparse
import threading
import time
from math import hypot

import cv2
import mediapipe as mp
import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAMERA_FPS = 30             # requested capture rate

# Width of the image actually handed to MediaPipe. The landmarks come back in
# normalised [0, 1] coordinates, so they scale straight back onto the
# full-resolution frame: the canvas and the camera feed still render native.
INFERENCE_WIDTH = 640
MODEL_COMPLEXITY = 1        # 0 is ~20% faster and slightly less accurate

HEADER_HEIGHT = 90          # height of the top HUD bar in pixels
STATUS_HEIGHT = 46          # height of the bottom status bar in pixels
BRUSH_THICKNESS = 8         # stroke thickness in pixels
ERASER_RADIUS = 45          # starting eraser radius in pixels
ERASER_RADIUS_MIN = 10
ERASER_RADIUS_MAX = 160
ERASER_RADIUS_STEP = 5

# The help overlay costs ~1.2 ms/frame in antialiased text, so it retires by
# itself once it has done its job. Press 'h' to bring it back.
HELP_TIMEOUT = 8.0          # seconds; 0 disables the auto-hide

# Index/middle tips must be closer than this fraction of the palm span for the
# gesture to count as "fingers held together" (scale invariant -> works at any
# distance from the camera).
ERASER_PROXIMITY_RATIO = 0.75

# --- Pen-down clutch -------------------------------------------------------
# All pinch distances are expressed as a fraction of the palm span so the
# gesture behaves the same near and far from the camera. Two thresholds give
# the clutch hysteresis: it takes a firm pinch to engage, and a clear release
# to disengage, which stops the pen flickering on the boundary.
PINCH_ENGAGE_RATIO = 0.38   # thumb tip <-> index tip: closer than this = pen down
PINCH_RELEASE_RATIO = 0.55  # ... further than this = pen up again
# Secondary trigger: index tip tucked back against the middle-finger base.
KNUCKLE_ENGAGE_RATIO = 0.45
KNUCKLE_RELEASE_RATIO = 0.62

# --- Stroke smoothing ------------------------------------------------------
# Exponential Moving Average on the tracked coordinates:
#     smooth = alpha * current + (1 - alpha) * previous_smooth
# alpha 1.0 = raw landmarks (jittery), lower = smoother but laggier.
EMA_ALPHA = 0.5
MAX_JUMP = 220              # px; a bigger jump breaks the stroke (tracking glitch)
MAX_JUMP_SQ = MAX_JUMP * MAX_JUMP

DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

# FPS read-out colour thresholds.
FPS_GOOD = 30.0
FPS_OK = 20.0

# HUD palette. The "action" entry is the clear button.
PALETTE = [
    {"name": "BLUE",   "color": (255, 0, 0)},      # BGR
    {"name": "GREEN",  "color": (0, 255, 0)},
    {"name": "RED",    "color": (0, 0, 255)},
    {"name": "YELLOW", "color": (0, 255, 255)},
    {"name": "CLEAR",  "color": (40, 40, 40), "action": "clear"},
]

# Feedback colours (BGR)
COLOR_PEN_DOWN = (0, 255, 0)        # green  - inking
COLOR_PEN_UP = (255, 255, 255)      # white  - hovering
COLOR_ERASE = (0, 0, 255)           # red    - eraser
COLOR_IDLE = (170, 170, 170)
COLOR_FPS_GOOD = (0, 230, 0)
COLOR_FPS_OK = (0, 200, 255)
COLOR_FPS_BAD = (0, 0, 255)

# Landmark indices (MediaPipe Hands topology)
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

MODE_IDLE = "IDLE"
MODE_PEN_UP = "PEN UP"
MODE_PEN_DOWN = "PEN DOWN"
MODE_ERASE = "ERASE"

FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------
# Threaded camera capture
# --------------------------------------------------------------------------

class FrameGrabber:
    """Pulls frames off the camera on a background thread.

    `cap.read()` blocks until the sensor has a frame - a third of the budget at
    30 fps - and calling it inline makes capture latency and processing latency
    add up instead of overlap. OpenCV releases the GIL inside `read()`, so a
    plain thread genuinely overlaps the two.

    Only the most recent frame is retained (no queue), so the main loop never
    works on a stale image. `read()` waits for a frame it has not seen yet, so
    the same capture is never processed twice and the FPS counter reports real
    throughput rather than repeated work.
    """

    def __init__(self, cap):
        self.cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._failed = False
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="capture",
                                        daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            with self._cond:
                if not ok:
                    self._failed = True
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, last_seq, timeout=2.0):
        """Block until a frame newer than `last_seq` lands.

        Returns (ok, frame, seq). `frame` is owned by the grabber - the caller
        must not write into it (the main loop flips it, which allocates).
        """
        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._failed or self._seq != last_seq, timeout)
            if not ready or self._failed:
                return False, None, last_seq
            return True, self._frame, self._seq

    def stop(self):
        """Shut the reader down. Returns True once the thread has really exited.

        The thread can only be sitting in `cap.read()`, which returns within a
        frame interval, so the join is generous. The caller must not release
        the capture until this returns True - freeing it out from under a live
        read is a crash.
        """
        self._running = False
        if self._thread is None:
            return True
        self._thread.join(timeout=2.0)
        alive = self._thread.is_alive()
        self._thread = None
        return not alive


class DirectGrabber:
    """Same interface as `FrameGrabber`, but reads inline (`--no-threaded-capture`)."""

    def __init__(self, cap):
        self.cap = cap
        self._seq = 0

    def start(self):
        return self

    def read(self, last_seq, timeout=None):
        ok, frame = self.cap.read()
        self._seq += 1
        return ok, frame, self._seq

    def stop(self):
        return True


# --------------------------------------------------------------------------
# Drawing canvas layer
# --------------------------------------------------------------------------

class DrawingCanvas:
    """An isolated BGR paint layer that is composited over the camera frame.

    The layer stores **premultiplied** colour: strokes are drawn antialiased
    over black, so a fringe pixel at coverage `a` already holds `colour * a`.
    Alongside it, `_inv` holds `255 * (1 - a)` - the inverse coverage - built
    by drawing the very same primitives in black onto a white field.

    Compositing is then the premultiplied "over" operator, two SIMD passes
    confined to the inked bounding box:

        frame = frame * (1 - a) + layer

    That replaces the old greyscale-convert / threshold / bitwise_and x2 /
    add chain, and it is both faster and *more correct*: the old binary mask
    stamped every antialiased edge pixel at its raw premultiplied value, which
    painted a dark outline around each stroke. This blends the edge into the
    camera image the way antialiasing intends.

    Overlapping strokes stay correct because AA drawing composes the same way:
    `layer = colour*a + layer*(1-a)` and `_inv = _inv*(1-a)`.
    """

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.layer = np.zeros((height, width, 3), dtype=np.uint8)
        # 255 = fully transparent (nothing painted), 0 = fully opaque ink.
        self._inv = np.full((height, width, 3), 255, dtype=np.uint8)
        self._empty = True
        self._x0 = self._y0 = self._x1 = self._y1 = 0

    # -- dirty-region bookkeeping -----------------------------------------

    def _mark(self, x0, y0, x1, y1, pad):
        """Grow the bounding box that compositing has to touch."""
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(self.width, x1 + pad + 1)
        y1 = min(self.height, y1 + pad + 1)
        if self._empty:
            self._x0, self._y0, self._x1, self._y1 = x0, y0, x1, y1
            self._empty = False
            return
        if x0 < self._x0:
            self._x0 = x0
        if y0 < self._y0:
            self._y0 = y0
        if x1 > self._x1:
            self._x1 = x1
        if y1 > self._y1:
            self._y1 = y1

    # -- painting ----------------------------------------------------------

    def clear(self):
        self.layer[:] = 0
        self._inv[:] = 255
        self._empty = True

    def draw_line(self, pt1, pt2, color, thickness):
        cv2.line(self.layer, pt1, pt2, color, thickness, lineType=cv2.LINE_AA)
        cv2.line(self._inv, pt1, pt2, (0, 0, 0), thickness, lineType=cv2.LINE_AA)
        self._mark(min(pt1[0], pt2[0]), min(pt1[1], pt2[1]),
                   max(pt1[0], pt2[0]), max(pt1[1], pt2[1]), thickness)

    def draw_dot(self, center, color, radius):
        """A single tap should still leave a mark, not nothing."""
        r = max(radius // 2, 1)
        cv2.circle(self.layer, center, r, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(self._inv, center, r, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        self._mark(center[0], center[1], center[0], center[1], r)

    def erase(self, center, radius):
        """Wipe painted pixels inside a circle: no colour, fully transparent."""
        cv2.circle(self.layer, center, radius, (0, 0, 0), -1)
        cv2.circle(self._inv, center, radius, (255, 255, 255), -1)

    # -- compositing -------------------------------------------------------

    def composite_into(self, frame):
        """Blend the paint layer onto `frame` in place, over the inked box only.

        Nothing is allocated, nothing outside the bounding box is read, and an
        untouched canvas costs a single branch.
        """
        if self._empty:
            return frame
        y0, y1, x0, x1 = self._y0, self._y1, self._x0, self._x1
        roi = frame[y0:y1, x0:x1]                      # a view: writes land in frame
        cv2.multiply(roi, self._inv[y0:y1, x0:x1], dst=roi, scale=1.0 / 255.0)
        cv2.add(roi, self.layer[y0:y1, x0:x1], dst=roi)
        return frame

    def save(self, path):
        cv2.imwrite(path, self.layer)


# --------------------------------------------------------------------------
# Hand tracking + finger state
# --------------------------------------------------------------------------

class HandTracker:
    """Thin wrapper over the classic mp.solutions.hands pipeline.

    The frame is downscaled to `infer_width` before the colour conversion, into
    buffers that are allocated once and reused, so the hot path does no
    per-frame allocation. MediaPipe returns normalised coordinates, so the
    landmarks are projected straight back onto the full-resolution frame and
    the canvas keeps rendering at native capture size.
    """

    def __init__(self, max_hands=1, model_complexity=MODEL_COMPLEXITY,
                 infer_width=INFERENCE_WIDTH):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self.infer_width = infer_width
        self._small = None
        self._rgb = None
        # Cached so the per-frame skeleton call does not rebuild the style dicts.
        self._landmark_style = self.mp_styles.get_default_hand_landmarks_style()
        self._connection_style = self.mp_styles.get_default_hand_connections_style()

    def close(self):
        self.hands.close()

    def _inference_rgb(self, frame_bgr):
        """Return the reusable, read-only RGB buffer to feed MediaPipe."""
        h, w = frame_bgr.shape[:2]

        if self.infer_width and w > self.infer_width:
            iw = self.infer_width
            ih = max(1, int(round(h * iw / w)))
            if self._small is None or self._small.shape[:2] != (ih, iw):
                self._small = np.empty((ih, iw, 3), dtype=np.uint8)
                self._rgb = np.empty((ih, iw, 3), dtype=np.uint8)
            cv2.resize(frame_bgr, (iw, ih), dst=self._small,
                       interpolation=cv2.INTER_AREA)
            src = self._small
        else:
            src = frame_bgr
            if self._rgb is None or self._rgb.shape != src.shape:
                self._rgb = np.empty(src.shape, dtype=np.uint8)

        # writeable has to go back on to let cvtColor fill the buffer, then off
        # again so MediaPipe treats it as read-only and skips its own copy.
        self._rgb.flags.writeable = True
        cv2.cvtColor(src, cv2.COLOR_BGR2RGB, dst=self._rgb)
        self._rgb.flags.writeable = False
        return self._rgb

    def find_landmarks(self, frame_bgr):
        """Return (pixel_landmarks, raw_landmarks) or (None, None).

        pixel_landmarks is a list of 21 (x, y) integer tuples in *full frame*
        space, regardless of the resolution inference ran at.
        """
        results = self.hands.process(self._inference_rgb(frame_bgr))

        if not results.multi_hand_landmarks:
            return None, None

        hand = results.multi_hand_landmarks[0]
        h, w = frame_bgr.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmark]
        return points, hand

    def draw_skeleton(self, frame, hand_landmarks):
        self.mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self._landmark_style,
            self._connection_style,
        )


def distance(pt1, pt2):
    """Euclidean distance between two (x, y) tuples - no NumPy scratch arrays."""
    return hypot(pt1[0] - pt2[0], pt1[1] - pt2[1])


def distance_sq(pt1, pt2):
    """Squared distance, for comparisons that do not need the square root."""
    dx = pt1[0] - pt2[0]
    dy = pt1[1] - pt2[1]
    return dx * dx + dy * dy


def palm_span(points):
    """Rough hand size in pixels; used to make gestures scale invariant."""
    span = distance(points[MIDDLE_MCP], points[WRIST])
    return span if span > 1.0 else 1.0


def fingers_up(points):
    """Return (thumb, index, middle, ring, pinky) booleans.

    For the four fingers a tip above (smaller y than) its PIP joint means the
    finger is extended. The thumb bends sideways instead, so it is compared
    horizontally against the pinky MCP: an extended thumb puts the tip further
    from the palm edge than its IP joint. That test needs no handedness label,
    so it survives the mirrored frame.

    Computed once per frame and passed to the gesture tests, rather than
    recomputed by each of them.
    """
    pinky_mcp_x = points[PINKY_MCP][0]
    thumb = (abs(points[THUMB_TIP][0] - pinky_mcp_x)
             > abs(points[THUMB_IP][0] - pinky_mcp_x))
    return (
        thumb,
        points[INDEX_TIP][1] < points[INDEX_PIP][1],
        points[MIDDLE_TIP][1] < points[MIDDLE_PIP][1],
        points[RING_TIP][1] < points[RING_PIP][1],
        points[PINKY_TIP][1] < points[PINKY_PIP][1],
    )


def eraser_gesture(points, fingers):
    """True for index + middle extended and held together."""
    _, index, middle, ring, pinky = fingers
    if not (index and middle) or ring or pinky:
        return False
    limit = ERASER_PROXIMITY_RATIO * palm_span(points)
    return distance_sq(points[INDEX_TIP], points[MIDDLE_TIP]) < limit * limit


def pen_gesture(fingers):
    """True when the index finger is held out on its own, ready to write.

    The thumb is deliberately ignored: it has to be free to move in and out of
    the pinch that works the clutch.
    """
    _, index, _, ring, pinky = fingers
    return index and not ring and not pinky


def midpoint(pt1, pt2):
    return ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)


# --------------------------------------------------------------------------
# Smoothing + clutch
# --------------------------------------------------------------------------

class EmaFilter:
    """Exponential moving average over a 2D point.

        smooth_x = int(alpha * curr_x + (1 - alpha) * prev_smooth_x)

    Kept as plain floats internally and rounded only on output, so the residual
    never quantises away at low alpha and no array is allocated per frame.
    """

    def __init__(self, alpha=EMA_ALPHA):
        self.alpha = alpha
        self.beta = 1.0 - alpha
        self.x = None
        self.y = None

    def reset(self):
        self.x = None
        self.y = None

    def update(self, point):
        px, py = point
        if self.x is None:
            self.x = float(px)
            self.y = float(py)
        else:
            a, b = self.alpha, self.beta
            self.x = a * px + b * self.x
            self.y = a * py + b * self.y
        # round() (not int(x + 0.5)) so the output matches the reference
        # implementation exactly, including the .5 and negative cases.
        return (round(self.x), round(self.y))


class PenClutch:
    """Latching pen-down trigger with hysteresis.

    Engages on a firm pinch (thumb tip to index tip, or index tip tucked back
    to the middle-finger base) and only releases once the fingers are clearly
    apart again. `strength` is a 0..1 reading of how closed the pinch is, used
    for the HUD meter.
    """

    _STRENGTH_SCALE = 1.0 / max(1.0 - PINCH_ENGAGE_RATIO, 1e-6)

    def __init__(self):
        self.down = False
        self.strength = 0.0

    def release(self):
        self.down = False

    def update(self, points):
        inv_span = 1.0 / palm_span(points)
        pinch = distance(points[THUMB_TIP], points[INDEX_TIP]) * inv_span
        knuckle = distance(points[INDEX_TIP], points[MIDDLE_MCP]) * inv_span

        # 0 = fingers wide open, 1 = closed far enough to engage.
        strength = (1.0 - pinch) * self._STRENGTH_SCALE
        self.strength = 0.0 if strength < 0.0 else (1.0 if strength > 1.0
                                                    else strength)

        if self.down:
            # Stay down until *both* triggers have clearly let go.
            self.down = (pinch < PINCH_RELEASE_RATIO
                         or knuckle < KNUCKLE_RELEASE_RATIO)
        else:
            self.down = (pinch < PINCH_ENGAGE_RATIO
                         or knuckle < KNUCKLE_ENGAGE_RATIO)

        return self.down


# --------------------------------------------------------------------------
# HUD
# --------------------------------------------------------------------------

class Header:
    """Top color-selection bar. Hover to highlight, pinch to commit.

    The filled palette bar never changes, so it is rendered once into `_strip`
    and alpha-blended over the header rows only. The old code copied the whole
    frame and blended all of it just to tint the top 90 rows.
    """

    def __init__(self, width, height=HEADER_HEIGHT, palette=PALETTE):
        self.width = width
        self.height = height
        self.palette = palette
        self.box_width = width // len(palette)
        self._last = len(palette) - 1

        self._strip = np.empty((height, width, 3), dtype=np.uint8)
        for idx, entry in enumerate(palette):
            x1, y1, x2, y2 = self.box_bounds(idx)
            cv2.rectangle(self._strip, (x1, y1), (x2, y2), entry["color"], -1)

        # Label positions are fixed too, so measure the text once.
        self._labels = []
        for idx, entry in enumerate(palette):
            x1, y1, x2, y2 = self.box_bounds(idx)
            label = entry["name"]
            (tw, th), _ = cv2.getTextSize(label, FONT, 0.7, 2)
            self._labels.append((
                label,
                (x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 + th) // 2),
                (255, 255, 255) if idx == self._last else (0, 0, 0),
            ))

    def box_bounds(self, idx):
        x1 = idx * self.box_width
        x2 = self.width if idx == self._last else x1 + self.box_width
        return x1, 0, x2, self.height

    def hit_test(self, point):
        """Return the palette index under `point`, or None."""
        x, y = point
        if not (0 <= y < self.height):
            return None
        idx = x // self.box_width
        if idx < 0:
            return None
        return int(idx if idx < self._last else self._last)

    def draw(self, frame, selected_idx, hovered_idx=None):
        roi = frame[:self.height]
        cv2.addWeighted(self._strip, 0.85, roi, 0.15, 0, dst=roi)

        for idx in range(len(self.palette)):
            x1, y1, x2, y2 = self.box_bounds(idx)
            if idx == selected_idx:
                border, thickness = (255, 255, 255), 4
            elif idx == hovered_idx:
                border, thickness = (230, 230, 230), 2
            else:
                border, thickness = (20, 20, 20), 1
            cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2),
                          border, thickness)

            label, origin, text_color = self._labels[idx]
            cv2.putText(frame, label, origin, FONT, 0.7, text_color, 2,
                        cv2.LINE_AA)


def draw_reticle(frame, point, mode, brush_color):
    """Targeting reticle at the fingertip, colour-coded by pen state.

    Filled green-ringed dot while inking, hollow white crosshair while
    hovering, red ring for the eraser.
    """
    if mode == MODE_PEN_DOWN:
        cv2.circle(frame, point, BRUSH_THICKNESS, brush_color, -1, cv2.LINE_AA)
        cv2.circle(frame, point, BRUSH_THICKNESS + 5, COLOR_PEN_DOWN, 2, cv2.LINE_AA)
        return

    color = COLOR_ERASE if mode == MODE_ERASE else (
        COLOR_PEN_UP if mode == MODE_PEN_UP else COLOR_IDLE)

    # Hollow ring + crosshair ticks: clearly "not touching the paper".
    cv2.circle(frame, point, 11, color, 1, cv2.LINE_AA)
    cv2.circle(frame, point, 2, color, -1, cv2.LINE_AA)
    x, y = point
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        cv2.line(frame, (x + dx * 14, y + dy * 14),
                 (x + dx * 19, y + dy * 19), color, 1, cv2.LINE_AA)


def draw_pinch_meter(frame, strength, pen_down, x, y):
    """Bar showing how closed the pinch is; green once the pen has engaged."""
    w, h = 90, 10
    cv2.rectangle(frame, (x, y - h), (x + w, y), (70, 70, 70), 1)
    fill = int(w * (0.0 if strength < 0.0 else 1.0 if strength > 1.0 else strength))
    if fill > 1:
        color = COLOR_PEN_DOWN if pen_down else (0, 200, 255)
        cv2.rectangle(frame, (x + 1, y - h + 1), (x + fill - 1, y - 1), color, -1)


def fps_color(fps):
    if fps >= FPS_GOOD:
        return COLOR_FPS_GOOD
    return COLOR_FPS_OK if fps >= FPS_OK else COLOR_FPS_BAD


HELP_LINES = (
    "Index up               -> pen UP (move without drawing)",
    "Pinch thumb + index    -> pen DOWN (draw); release to lift",
    "Index+middle together  -> erase",
    "Pinch inside top bar   -> pick color / clear",
    "[ ]  eraser size   c  clear   s  save   h  help   q  quit",
)

MODE_COLORS = {
    MODE_PEN_DOWN: COLOR_PEN_DOWN,
    MODE_PEN_UP: COLOR_PEN_UP,
    MODE_ERASE: COLOR_ERASE,
    MODE_IDLE: COLOR_IDLE,
}


class StatusBar:
    """Bottom status strip: mode, colour chip, eraser size, pinch meter, FPS.

    Like the header, the dim backing is a cached strip blended over its own
    rows only - no whole-frame copy per frame.
    """

    def __init__(self, width, height=STATUS_HEIGHT):
        self.width = width
        self.height = height
        self._strip = np.full((height, width, 3), 18, dtype=np.uint8)

    def draw(self, frame, mode, color, eraser_radius, fps, pinch_strength,
             show_help):
        h = frame.shape[0]
        bar_top = h - self.height
        roi = frame[bar_top:]
        cv2.addWeighted(self._strip, 0.7, roi, 0.3, 0, dst=roi)

        baseline = h - 16
        cv2.putText(frame, "MODE: " + mode, (16, baseline), FONT, 0.7,
                    MODE_COLORS[mode], 2, cv2.LINE_AA)

        cv2.circle(frame, (250, h - 22), 13, color, -1)
        cv2.circle(frame, (250, h - 22), 13, (255, 255, 255), 1)

        cv2.putText(frame, f"ERASER: {eraser_radius}px", (285, baseline),
                    FONT, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.putText(frame, "PINCH", (470, baseline), FONT, 0.6,
                    (220, 220, 220), 1, cv2.LINE_AA)
        draw_pinch_meter(frame, pinch_strength, mode == MODE_PEN_DOWN,
                         540, h - 12)

        cv2.putText(frame, f"FPS: {fps:4.1f}", (self.width - 130, baseline),
                    FONT, 0.6, fps_color(fps), 2, cv2.LINE_AA)

        if show_help:
            y = HEADER_HEIGHT + 30
            for line in HELP_LINES:
                cv2.putText(frame, line, (16, y), FONT, 0.6, (0, 0, 0), 3,
                            cv2.LINE_AA)
                cv2.putText(frame, line, (16, y), FONT, 0.6, (255, 255, 255),
                            1, cv2.LINE_AA)
                y += 26


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------

class AirCanvasApp:
    def __init__(self, camera_index=0, width=FRAME_WIDTH, height=FRAME_HEIGHT,
                 show_skeleton=True, alpha=EMA_ALPHA,
                 infer_width=INFERENCE_WIDTH,
                 model_complexity=MODEL_COMPLEXITY,
                 camera_fps=CAMERA_FPS, threaded_capture=True):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera_index}. "
                "Try --camera 1, and check macOS camera permissions for your terminal."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, camera_fps)
        # Keep the driver from handing us a backlog of stale frames.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # The camera may ignore the requested size, so trust the first frame.
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera opened but returned no frames.")
        self.height, self.width = frame.shape[:2]

        self.canvas = DrawingCanvas(self.width, self.height)
        self.header = Header(self.width)
        self.status = StatusBar(self.width)
        self.tracker = HandTracker(max_hands=1,
                                   model_complexity=model_complexity,
                                   infer_width=infer_width)
        grabber_cls = FrameGrabber if threaded_capture else DirectGrabber
        self.grabber = grabber_cls(self.cap)

        self.show_skeleton = show_skeleton
        self.show_help = True
        self.selected_idx = 0
        self.eraser_radius = ERASER_RADIUS

        self.clutch = PenClutch()
        self.pen_ema = EmaFilter(alpha)
        self.eraser_ema = EmaFilter(alpha)

        # prev_point is the anchor of the stroke in progress. None == pen up,
        # so the next segment starts fresh instead of joining two letters.
        self.prev_point = None
        self.header_applied_idx = None
        self.fps = 0.0

    # -- helpers ----------------------------------------------------------

    @property
    def brush_color(self):
        return PALETTE[self.selected_idx]["color"]

    def lift_pen(self):
        """Drop the stroke anchor. Called on every non-drawing frame."""
        self.prev_point = None
        self.header_applied_idx = None

    def reset_tracking(self):
        """Full reset: pen up, clutch released, smoothing history dropped."""
        self.lift_pen()
        self.clutch.release()
        self.pen_ema.reset()
        self.eraser_ema.reset()

    def apply_header(self, idx):
        """Commit a palette hit once per press, not once per frame."""
        if idx == self.header_applied_idx:
            return
        self.header_applied_idx = idx

        entry = PALETTE[idx]
        if entry.get("action") == "clear":
            self.canvas.clear()
        else:
            self.selected_idx = idx

    def ink(self, cursor):
        """Extend the current stroke to `cursor`, starting one if needed."""
        if self.prev_point is None:
            self.canvas.draw_dot(cursor, self.brush_color, BRUSH_THICKNESS)
        elif distance_sq(cursor, self.prev_point) <= MAX_JUMP_SQ:
            self.canvas.draw_line(self.prev_point, cursor,
                                  self.brush_color, BRUSH_THICKNESS)
        self.prev_point = cursor

    # -- per-frame logic --------------------------------------------------

    def process(self, frame):
        """Advance one frame. Returns (mode, hovered_header_idx)."""
        points, hand_landmarks = self.tracker.find_landmarks(frame)

        if points is None:
            self.reset_tracking()
            return MODE_IDLE, None

        if self.show_skeleton:
            self.tracker.draw_skeleton(frame, hand_landmarks)

        # One finger-state read per frame, shared by both gesture tests.
        fingers = fingers_up(points)

        # --- Eraser wins over the pen -----------------------------------
        if eraser_gesture(points, fingers):
            # Erasing is never a continuation of a stroke.
            self.lift_pen()
            self.clutch.release()
            self.pen_ema.reset()

            center = self.eraser_ema.update(
                midpoint(points[INDEX_TIP], points[MIDDLE_TIP]))
            if center[1] >= self.header.height:
                self.canvas.erase(center, self.eraser_radius)

            cv2.circle(frame, center, self.eraser_radius, COLOR_ERASE, 2, cv2.LINE_AA)
            cv2.circle(frame, center, self.eraser_radius - 6, (60, 60, 60), 1)
            draw_reticle(frame, center, MODE_ERASE, self.brush_color)
            return MODE_ERASE, None

        self.eraser_ema.reset()

        # --- No pen gesture at all --------------------------------------
        if not pen_gesture(fingers):
            self.reset_tracking()
            draw_reticle(frame, points[INDEX_TIP], MODE_IDLE, self.brush_color)
            return MODE_IDLE, None

        # --- Pen: the clutch decides whether ink flows -------------------
        pen_down = self.clutch.update(points)
        # The cursor is smoothed every frame the hand is up, so by the time the
        # pinch closes the EMA has already converged - no lag tail on stroke 1.
        cursor = self.pen_ema.update(points[INDEX_TIP])
        hovered_idx = self.header.hit_test(cursor)

        if not pen_down:
            self.lift_pen()
            draw_reticle(frame, cursor, MODE_PEN_UP, self.brush_color)
            return MODE_PEN_UP, hovered_idx

        if hovered_idx is not None:
            # Pressing inside the HUD selects; it must not leave a stroke.
            self.prev_point = None
            self.apply_header(hovered_idx)
        else:
            self.header_applied_idx = None
            self.ink(cursor)

        draw_reticle(frame, cursor, MODE_PEN_DOWN, self.brush_color)
        return MODE_PEN_DOWN, hovered_idx

    def run(self):
        window = "Air Canvas"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, self.width, self.height)

        self.grabber.start()
        seq = 0
        last_t = time.perf_counter()
        started = last_t
        frames = 0
        help_until = last_t + HELP_TIMEOUT if HELP_TIMEOUT else None

        try:
            while True:
                ok, raw, seq = self.grabber.read(seq)
                if not ok:
                    print("Dropped frame from camera; stopping.")
                    break

                # flip allocates the output, so the grabber's buffer is never
                # written to and this frame is ours to draw on.
                frame = cv2.flip(raw, 1)  # mirror -> moving right moves right
                mode, hovered_idx = self.process(frame)

                self.canvas.composite_into(frame)
                self.header.draw(frame, self.selected_idx, hovered_idx)

                now = time.perf_counter()
                dt = now - last_t
                last_t = now
                if dt > 0.0:
                    instant = 1.0 / dt
                    # Light EMA: smooth enough to read, no history buffer.
                    self.fps = instant if frames == 0 else (
                        0.9 * self.fps + 0.1 * instant)
                frames += 1

                if help_until is not None and self.show_help and now > help_until:
                    self.show_help = False

                self.status.draw(frame, mode, self.brush_color,
                                 self.eraser_radius, self.fps,
                                 self.clutch.strength, self.show_help)

                cv2.imshow(window, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord('c'):
                    self.canvas.clear()
                    self.lift_pen()
                elif key == ord('h'):
                    self.show_help = not self.show_help
                    help_until = None      # a manual toggle wins from now on
                elif key == ord('s'):
                    path = time.strftime("air_canvas_%Y%m%d_%H%M%S.png")
                    self.canvas.save(path)
                    print(f"Saved canvas to {path}")
                elif key == ord('['):
                    self.eraser_radius = max(ERASER_RADIUS_MIN,
                                             self.eraser_radius - ERASER_RADIUS_STEP)
                elif key == ord(']'):
                    self.eraser_radius = min(ERASER_RADIUS_MAX,
                                             self.eraser_radius + ERASER_RADIUS_STEP)

                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            elapsed = time.perf_counter() - started
            if frames and elapsed > 0:
                print(f"{frames} frames in {elapsed:.1f}s "
                      f"({frames / elapsed:.1f} FPS average)")
            self.cleanup()

    def cleanup(self):
        # Only release the camera once the reader thread is provably done with
        # it; on the (unobserved) chance it is wedged, leak it rather than free
        # it underneath a live read.
        if self.grabber.stop():
            self.cap.release()
        self.tracker.close()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Air Canvas / Virtual Painter")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH)
    parser.add_argument("--height", type=int, default=FRAME_HEIGHT)
    parser.add_argument("--fps", type=int, default=CAMERA_FPS,
                        help="capture rate to request from the camera "
                             "(default %(default)s)")
    parser.add_argument("--infer-width", type=int, default=INFERENCE_WIDTH,
                        help="width the frame is scaled to before hand tracking; "
                             "0 = track at full resolution (default %(default)s)")
    parser.add_argument("--model-complexity", type=int, choices=(0, 1),
                        default=MODEL_COMPLEXITY,
                        help="MediaPipe hand model: 0 is faster, 1 is more "
                             "accurate (default %(default)s)")
    parser.add_argument("--alpha", type=float, default=EMA_ALPHA,
                        help="EMA smoothing factor, 0<alpha<=1 "
                             "(lower = smoother, default %(default)s)")
    parser.add_argument("--no-skeleton", action="store_true",
                        help="hide the hand landmark overlay")
    parser.add_argument("--no-threaded-capture", action="store_true",
                        help="read the camera inline instead of on a background "
                             "thread (slower; for debugging)")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0.0 < args.alpha <= 1.0:
        raise SystemExit("--alpha must be in (0, 1]")
    if args.infer_width < 0:
        raise SystemExit("--infer-width must be >= 0")
    app = AirCanvasApp(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        show_skeleton=not args.no_skeleton,
        alpha=args.alpha,
        infer_width=args.infer_width,
        model_complexity=args.model_complexity,
        camera_fps=args.fps,
        threaded_capture=not args.no_threaded_capture,
    )
    app.run()


if __name__ == "__main__":
    main()
