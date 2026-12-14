#!/usr/bin/env python3
"""Frame-by-frame manual review tool: step through a video alongside the
per-track predictions scripts/test_tracking_head_pose_and_gaze_on_video.py
exported with --export-jsonl, and label ground truth for (a) whether each
person is actually looking at the robot and (b) whether the tracker's
track_ids actually correspond to real, persistent identities, and (c) the
moment each person noticed the robot (AW-16: what awareness is scored
against, as opposed to "looking right now"). Labels are
saved as frame intervals (not one entry per frame) next to the predictions
file - see _label_io.py for the on-disk format and why.

Usage:
    source .venv/bin/activate
    python3 scripts/label_review_tool.py path/to/video.mp4 \\
        --predictions test_output/video.jsonl

    # a live run recorded with record:=true (docs/context/run_recorder.md):
    python3 scripts/label_review_tool.py ~/human_awareness_runs/<run>/camera.mkv \\
        --predictions ~/human_awareness_runs/<run>/predictions.jsonl
    # its markers.jsonl (problems marked live) is picked up automatically

Keys:
    Right/d / Left/a   step 1 frame
    ]/[                jump 10 frames
    n / N              jump to next/previous frame where a labeled track's
                       gaze label disagrees with its prediction
    e / E              jump to next/previous "track event" frame (a track_id
                       entering or leaving the frame)
    m / M              jump to next/previous problem marker (recorded runs)
    click a box        select that track (required for the labels below)
    l / k / u          label selected track at this frame: looking /
                       not_looking / unsure (extends the open interval)
    o                  the selected person NOTICED the robot at this frame
                       (moves the moment if already set)
    O / U              the selected person NEVER noticed it / UNSURE
    C                  clear the selected person's notice label
    g                  go to the selected person's labeled noticed frame
    w / W              jump to next/previous frame where the selected
                       track's awareness crosses --aware-threshold (label
                       the moment from the video first, then compare)
    i                  rename the selected track's person_id (merge with
                       another track_id by giving it the same person_id -
                       use this when the tracker gave the same real person
                       two different IDs, i.e. an ID switch)
    x                  split the selected track's identity segment at this
                       frame into a new person_id (use this when the
                       tracker fused two different real people under one
                       track_id, i.e. a false merge)
    s                  save labels now (also auto-saved on any exit: q/Esc,
                       closing the window, or the process being terminated)
    h                  toggle help overlay
    q/Esc              save and quit
"""

import argparse
import json
import signal
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _label_io import (
    DEFAULT_AWARE_THRESHOLD,
    DEFAULT_MIN_AWARE_CONFIDENCE,
    GAZE_LOOKING,
    GAZE_NOT_LOOKING,
    GAZE_UNSURE,
    NOTICE_NEVER,
    NOTICE_NOTICED,
    NOTICE_UNSURE,
    Labels,
    default_labels_path,
    load_predictions,
    row_is_aware,
)
from _video_rotation import ensure_upright

WINDOW = "label_review_tool"
LOOKING_COLOR = (0, 220, 0)
NOT_LOOKING_COLOR = (0, 0, 230)
NO_PREDICTION_COLOR = (160, 160, 160)
SELECTED_COLOR = (0, 255, 255)
LABEL_MARK_COLOR = (255, 255, 255)
JUMP_SMALL = 1
JUMP_BIG = 10

GAZE_KEYS = {ord("l"): GAZE_LOOKING, ord("k"): GAZE_NOT_LOOKING, ord("u"): GAZE_UNSURE}
NOTICE_KEYS = {ord("o"): NOTICE_NOTICED, ord("O"): NOTICE_NEVER, ord("U"): NOTICE_UNSURE}
NOTICE_BANNER_COLOR = (160, 90, 0)


def letter_key(key: int) -> int | None:
    """The character of a plain key press, None for X11 function keys
    (0xFFxx keysyms: Page Up is 0xFF55, which & 0xFF would read as 'U')."""
    return None if (key & 0xFF00) == 0xFF00 else key & 0xFF


def notice_text(labels: Labels, person_id: str) -> str:
    notice = labels.notice_for(person_id)
    if notice is None:
        return ""
    if notice.status == NOTICE_NOTICED:
        return f" | noticed@{notice.frame}"
    return " | never noticed" if notice.status == NOTICE_NEVER else " | notice unsure"


def row_at(predictions_by_frame: dict, frame: int, track_id: int | None = None) -> dict | None:
    """The selected track's row at `frame`, else any row there (for its
    timestamp), else None."""
    rows = predictions_by_frame.get(frame, [])
    for row in rows:
        if row["track_id"] == track_id:
            return row
    return rows[0] if rows else None


def find_next_awareness_crossing(predictions_by_frame: dict, track_id: int, start: int, step: int,
                                 threshold: float, min_confidence: float) -> int | None:
    """Next frame (in `step`'s direction) where the track's "aware" state
    differs from the previous frame it was seen in, by the scorer's rule."""
    frames = sorted(f for f, rows in predictions_by_frame.items()
                    if any(r["track_id"] == track_id and r.get("awareness_value") is not None for r in rows))
    states = {f: row_is_aware(row_at(predictions_by_frame, f, track_id), threshold, min_confidence)
              for f in frames}
    changes = [b for a, b in zip(frames, frames[1:]) if states[a] != states[b]]
    if frames and states[frames[0]]:
        changes.insert(0, frames[0])  # aware from its very first frame
    candidates = [f for f in changes if (f > start if step > 0 else f < start)]
    if not candidates:
        return None
    return min(candidates) if step > 0 else max(candidates)


def track_ids_at(predictions_by_frame: dict, frame: int) -> set:
    return {row["track_id"] for row in predictions_by_frame.get(frame, [])}


def find_next_event_frame(predictions_by_frame: dict, total_frames: int, start: int, step: int) -> int | None:
    """A "track event" frame: the set of track_ids visible differs from the
    previous frame (someone appeared or disappeared) - lets you jump
    straight to track boundaries instead of scrubbing to find them."""
    frame = start
    prev_ids = track_ids_at(predictions_by_frame, frame)
    frame += step
    while 0 <= frame < total_frames:
        ids = track_ids_at(predictions_by_frame, frame)
        if ids != prev_ids:
            return frame
        prev_ids = ids
        frame += step
    return None


def find_next_disagreement_frame(predictions_by_frame: dict, labels: Labels, total_frames: int,
                                  start: int, step: int) -> int | None:
    frame = start + step
    while 0 <= frame < total_frames:
        for row in predictions_by_frame.get(frame, []):
            gt = labels.gaze_label_for(row["track_id"], frame)
            if gt in (GAZE_LOOKING, GAZE_NOT_LOOKING):
                predicted = GAZE_LOOKING if row["is_looking"] else GAZE_NOT_LOOKING
                if predicted != gt:
                    return frame
        frame += step
    return None


def load_markers(path: Path | None) -> list:
    """Problem markers from a recorded run's markers.jsonl, sorted by frame
    ([] if there's no such file)."""
    if path is None or not path.exists():
        return []
    markers = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(markers, key=lambda m: m["frame"])


def find_next_marker_frame(markers: list, start: int, step: int) -> int | None:
    frames = [m["frame"] for m in markers]
    candidates = [f for f in frames if f > start] if step > 0 else [f for f in frames if f < start]
    if not candidates:
        return None
    return min(candidates) if step > 0 else max(candidates)


def live_debug_text(row: dict) -> str | None:
    """The gaze-stage numbers a recorded live run adds to each row (the
    video script's export doesn't have them)."""
    if "iris_offset" not in row or not row["head_pose_valid"]:
        return None
    parts = [f"src {row.get('gaze_source')}"]
    if row.get("theta_to_robot_deg") is not None:
        parts.append(f"theta {row['theta_to_robot_deg']:.1f} d {row['distance_m']:.2f}m")
    parts.append(f"iris off {row['iris_offset']:.2f}" if row["iris_offset"] is not None else "iris -")
    if row.get("eyes_averted"):
        parts.append("AVERTED")
    if row.get("awareness_value") is not None:
        parts.append(f"aware {row['awareness_value']:.2f}")
    return " | ".join(parts)


def prompt_text(base_frame, prompt: str) -> str | None:
    """Minimal inline text entry: no native text box in a bare OpenCV
    window, so this redraws `base_frame` with the prompt + typed-so-far
    text each keystroke until Enter/Esc. Good enough for the short
    person_id strings this tool ever asks for."""
    typed = ""
    while True:
        img = base_frame.copy()
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 50), (img.shape[1], h), (30, 30, 30), -1)
        cv2.putText(img, f"{prompt}: {typed}_", (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    LABEL_MARK_COLOR, 2)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10):  # Enter
            return typed if typed else None
        if key == 27:  # Esc
            return None
        if key in (8, 127):  # Backspace
            typed = typed[:-1]
        elif 32 <= key < 127:
            typed += chr(key)


def draw_frame(frame, predictions_by_frame: dict, labels: Labels, frame_idx: int,
               selected_track_id: int | None, show_help: bool, markers: list = ()):
    annotated = frame.copy()
    for row in predictions_by_frame.get(frame_idx, []):
        x1, y1, x2, y2 = row["bbox"]
        predicted_looking = row["is_looking"]
        color = LOOKING_COLOR if predicted_looking else NOT_LOOKING_COLOR
        if not row["head_pose_valid"]:
            color = NO_PREDICTION_COLOR
        is_selected = row["track_id"] == selected_track_id
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4 if is_selected else 2)
        if is_selected:
            # A thick outline in its own colour, so the selection still reads
            # once the window is scaled down to fit a small screen.
            cv2.rectangle(annotated, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), SELECTED_COLOR, 4)
            cv2.putText(annotated, "SELECTED", (x1 + 6, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        SELECTED_COLOR, 2)

        person_id = labels.person_id_for(row["track_id"], frame_idx)
        pred_text = "LOOKING" if predicted_looking else "not looking"
        gt_label = labels.gaze_label_for(row["track_id"], frame_idx)
        gt_text = f" | GT:{gt_label}" if gt_label else ""
        gt_text += notice_text(labels, person_id)
        cv2.putText(annotated, f"id {row['track_id']} ({person_id}) pred:{pred_text}{gt_text}",
                    (x1, max(y1 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        debug = live_debug_text(row) if row["track_id"] == selected_track_id else None
        if debug is None and row["track_id"] == selected_track_id and row.get("awareness_value") is not None:
            debug = f"aware {row['awareness_value']:.2f} conf {row.get('awareness_confidence') or 0.0:.2f}"
        if debug:
            cv2.putText(annotated, debug, (x1, min(y2 + 20, annotated.shape[0] - 40)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, SELECTED_COLOR, 1)

    noticed_here = sorted(pid for pid, n in labels.notice_labels.items()
                          if n.status == NOTICE_NOTICED and n.frame == frame_idx)
    if noticed_here:
        text = "NOTICED THE ROBOT: " + ", ".join(noticed_here)
        cv2.rectangle(annotated, (0, 30), (annotated.shape[1], 58), NOTICE_BANNER_COLOR, -1)
        cv2.putText(annotated, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, LABEL_MARK_COLOR, 2)

    notes = [m.get("note") or "(no note)" for m in markers if m["frame"] == frame_idx]
    if notes:
        text = "MARKER: " + " / ".join(notes)
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 30), (0, 0, 160), -1)
        cv2.putText(annotated, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, LABEL_MARK_COLOR, 2)

    total = frame.shape[0]
    bar_y = total - 28
    cv2.rectangle(annotated, (0, bar_y), (annotated.shape[1], total), (30, 30, 30), -1)
    sel_text = f"selected: track {selected_track_id}" if selected_track_id is not None else "selected: none"
    marker_text = f" | {len(markers)} markers (m/M)" if markers else ""
    cv2.putText(annotated, f"frame {frame_idx} | {sel_text}{marker_text} | 'h' for help",
                (10, total - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, LABEL_MARK_COLOR, 1)

    if show_help:
        for i, line in enumerate(__doc__.split("Keys:")[1].strip("\n").splitlines()):
            cv2.putText(annotated, line, (10, 25 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        LABEL_MARK_COLOR, 1)
    return annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--predictions", required=True, help="path to the --export-jsonl output")
    parser.add_argument("--labels", default=None,
                         help="path to the labels JSON (default: <predictions>.labels.json)")
    parser.add_argument(
        "--max-display-width", type=int, default=1000,
        help="shrink the window to fit this width if the video is wider (e.g. a portrait phone "
        "clip's height commonly exceeds a small/remote screen) - clicks are mapped back to the "
        "video's real resolution, so selection stays accurate at any scale",
    )
    parser.add_argument("--max-display-height", type=int, default=680)
    parser.add_argument("--markers", default=None,
                         help="problem markers of a recorded run (default: markers.jsonl next to the predictions)")
    parser.add_argument("--aware-threshold", type=float, default=DEFAULT_AWARE_THRESHOLD,
                         help="awareness_value the w/W jumps treat as 'aware' (same rule as the scorer)")
    parser.add_argument("--min-aware-confidence", type=float, default=DEFAULT_MIN_AWARE_CONFIDENCE)
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    labels_path = Path(args.labels) if args.labels else default_labels_path(predictions_path)

    predictions_by_frame = load_predictions(predictions_path)
    markers = load_markers(Path(args.markers) if args.markers else predictions_path.parent / "markers.jsonl")
    if markers:
        print(f"{len(markers)} problem markers - m / M jumps between them", flush=True)
    labels = Labels.load_or_init(labels_path, predictions_by_frame, video=args.video)

    # Predictions were computed against the rotation-corrected video (every
    # export script runs footage through ensure_upright first - see
    # _video_rotation.py) - opening the raw path here would draw those same
    # bboxes onto still-rotated frames.
    cap = cv2.VideoCapture(str(ensure_upright(Path(args.video))))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print("Could not read frame count from video.")
        return
    frame_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
    frame_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1
    # A portrait phone clip's height commonly exceeds a small/remote screen
    # (e.g. 1024px tall on a 725px-tall display) - never scale up, only
    # down, and always by the same factor on both axes.
    display_scale = min(1.0, args.max_display_width / frame_w, args.max_display_height / frame_h)

    # Start on the first frame that actually has a prediction, not frame 0 -
    # a clip's first couple of frames commonly have no detection yet, which
    # otherwise looks identical to "the tool is broken, no boxes anywhere".
    start_frame = min(predictions_by_frame.keys()) if predictions_by_frame else 0
    state = {"frame": start_frame, "selected": None}

    def on_mouse(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # (x, y) arrive in displayed-window pixels, which are smaller than
        # the video's real resolution whenever display_scale < 1 - map back
        # before testing against bboxes in the video's own coordinates.
        orig_x, orig_y = x / display_scale, y / display_scale
        candidates = []
        for row in predictions_by_frame.get(state["frame"], []):
            x1, y1, x2, y2 = row["bbox"]
            if x1 <= orig_x <= x2 and y1 <= orig_y <= y2:
                candidates.append(row)
        if candidates:
            # smallest box wins when boxes overlap - usually the more
            # specific/foreground pick in a crowd
            candidates.sort(key=lambda r: (r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]))
            state["selected"] = candidates[0]["track_id"]

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    # A plain SIGTERM/SIGHUP would otherwise kill the process without running
    # the finally block below, silently discarding everything since the last 's'.
    def exit_on_signal(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, exit_on_signal)
    signal.signal(signal.SIGHUP, exit_on_signal)

    show_help = False
    current_cap_frame = -1  # force an initial seek
    frame_img = None

    try:
        while True:
            frame_idx = max(0, min(state["frame"], total_frames - 1))
            state["frame"] = frame_idx
            if frame_idx != current_cap_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame_img = cap.read()
                if not ok:
                    break
                current_cap_frame = frame_idx

            annotated = draw_frame(frame_img, predictions_by_frame, labels, frame_idx,
                                    state["selected"], show_help, markers)
            if display_scale < 1.0:
                display_frame = cv2.resize(annotated, (int(frame_w * display_scale), int(frame_h * display_scale)))
            else:
                display_frame = annotated
            cv2.imshow(WINDOW, display_frame)
            # A short timeout, not an indefinite wait: OpenCV only services
            # mouse-click callbacks while waitKey is running, but only
            # redraws on the NEXT loop iteration - an indefinite wait would
            # mean a click's effect (selection highlight) doesn't appear
            # until some unrelated key is pressed afterward.
            key = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # closed with the window's X button
            if key == -1:
                continue
            key_low = key & 0xFF

            if key_low in (27, ord("q")):
                break
            elif key_low == ord("s"):
                labels.save(labels_path)
                print(f"Saved labels -> {labels_path}", flush=True)
            elif key_low == ord("h"):
                show_help = not show_help
            elif key in (65363, 2555904, 83) or key_low == ord("d"):  # right arrow (X11/Windows) or 'd'
                state["frame"] += JUMP_SMALL
            elif key in (65361, 2424832, 81) or key_low == ord("a"):  # left arrow or 'a'
                state["frame"] -= JUMP_SMALL
            elif key_low == ord("]"):
                state["frame"] += JUMP_BIG
            elif key_low == ord("["):
                state["frame"] -= JUMP_BIG
            elif key_low == ord("n"):
                nxt = find_next_disagreement_frame(predictions_by_frame, labels, total_frames, frame_idx, +1)
                if nxt is not None:
                    state["frame"] = nxt
            elif key_low == ord("N"):
                nxt = find_next_disagreement_frame(predictions_by_frame, labels, total_frames, frame_idx, -1)
                if nxt is not None:
                    state["frame"] = nxt
            elif key_low == ord("e"):
                nxt = find_next_event_frame(predictions_by_frame, total_frames, frame_idx, +1)
                if nxt is not None:
                    state["frame"] = nxt
            elif key_low == ord("E"):
                nxt = find_next_event_frame(predictions_by_frame, total_frames, frame_idx, -1)
                if nxt is not None:
                    state["frame"] = nxt
            elif key_low in (ord("m"), ord("M")):
                nxt = find_next_marker_frame(markers, frame_idx, +1 if key_low == ord("m") else -1)
                if nxt is not None:
                    state["frame"] = nxt
            elif letter_key(key) in NOTICE_KEYS and state["selected"] is not None:
                person_id = labels.person_id_for(state["selected"], frame_idx)
                status = NOTICE_KEYS[letter_key(key)]
                row = row_at(predictions_by_frame, frame_idx, state["selected"])
                labels.set_notice(person_id, status, frame_idx,
                                  row.get("timestamp_s") if row else None, row.get("stamp_ns") if row else None)
                where = f" at frame {frame_idx}" if status == NOTICE_NOTICED else ""
                print(f"{person_id}: {status}{where}", flush=True)
            elif letter_key(key) == ord("C") and state["selected"] is not None:
                person_id = labels.person_id_for(state["selected"], frame_idx)
                if labels.clear_notice(person_id):
                    print(f"{person_id}: notice label cleared", flush=True)
            elif key_low == ord("g") and state["selected"] is not None:
                notice = labels.notice_for(labels.person_id_for(state["selected"], frame_idx))
                if notice is not None and notice.status == NOTICE_NOTICED:
                    state["frame"] = notice.frame
            elif letter_key(key) in (ord("w"), ord("W")) and state["selected"] is not None:
                nxt = find_next_awareness_crossing(
                    predictions_by_frame, state["selected"], frame_idx, +1 if letter_key(key) == ord("w") else -1,
                    args.aware_threshold, args.min_aware_confidence)
                if nxt is not None:
                    state["frame"] = nxt
            elif key_low in GAZE_KEYS and state["selected"] is not None:
                labels.set_gaze_label(state["selected"], frame_idx, GAZE_KEYS[key_low])
            elif key_low == ord("i") and state["selected"] is not None:
                new_id = prompt_text(display_frame, "new person_id for this track")
                if new_id:
                    labels.set_person_id(state["selected"], frame_idx, new_id)
            elif key_low == ord("x") and state["selected"] is not None:
                new_id = prompt_text(display_frame, "new person_id from this frame onward")
                if new_id:
                    if not labels.split_segment(state["selected"], frame_idx, new_id):
                        print("Can't split here (frame is already a segment start).")
    finally:
        labels.save(labels_path)
        print(f"Saved labels -> {labels_path}", flush=True)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
