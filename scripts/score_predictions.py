#!/usr/bin/env python3
"""Scores exported predictions (scripts/test_tracking_head_pose_and_gaze_
on_video.py --export-jsonl) against manual ground truth
(scripts/label_review_tool.py's labels.json) - a gaze/awareness confusion
matrix (precision/recall/false-positive rate), ReID error counts (ID
switches, false merges), and the exact frame ranges of every disagreement
so you can jump straight to them in the review tool instead of re-scrubbing
a whole clip.

With notice labels (the review tool's o/O/U keys, AW-16) it also scores
awareness over time per person: when awareness_value first reaches
--aware-threshold (with awareness_confidence >= --min-aware-confidence)
compared to the labeled moment the person noticed the robot - detection
latency, missed people, and false "aware" (before the moment, or for a
person who never noticed it), the last listed first since a false "aware"
is worse than "unknown".

Usage:
    source .venv/bin/activate
    python3 scripts/score_predictions.py test_output/video1.jsonl test_output/video2.jsonl
    # labels default to <predictions>.labels.json next to each; override with
    # --labels one/path/per/predictions/file, same order
    # awareness (AW-16) options:
    python3 scripts/score_predictions.py run/predictions.jsonl --aware-threshold 0.6 \
        --min-aware-confidence 0.3 --early-tolerance-s 0.0 --awareness-csv aw.csv
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _label_io import (
    DEFAULT_AWARE_THRESHOLD,
    DEFAULT_MIN_AWARE_CONFIDENCE,
    GAZE_LOOKING,
    GAZE_NOT_LOOKING,
    NOTICE_NEVER,
    NOTICE_NOTICED,
    NOTICE_UNSURE,
    Labels,
    default_labels_path,
    load_predictions,
    row_is_aware,
)

# Per-person awareness outcomes.
DETECTED = "detected"                # noticed; became aware at/after the moment
MISSED = "missed"                    # noticed; seen afterwards but never became aware
FALSE_AWARE_EARLY = "false_aware_early"  # noticed; "aware" before the moment
FALSE_AWARE_NEVER = "false_aware_never"  # never noticed, but went "aware"
CORRECT_NEVER = "correct_never"      # never noticed, never "aware"
NOT_OBSERVED = "not_observed"        # no awareness rows to judge (after the moment)
EXCLUDED_UNSURE = "excluded_unsure"  # labeled unsure
FALSE_AWARE = (FALSE_AWARE_EARLY, FALSE_AWARE_NEVER)


def frame_ranges(frames: list) -> list:
    """Collapses a sorted list of frame numbers into [start, end] runs, for
    compact "here's where it disagreed" reporting."""
    if not frames:
        return []
    frames = sorted(frames)
    ranges = [[frames[0], frames[0]]]
    for f in frames[1:]:
        if f <= ranges[-1][1] + 1:
            ranges[-1][1] = f
        else:
            ranges.append([f, f])
    return ranges


def score_gaze(predictions_by_frame: dict, labels: Labels) -> dict:
    tp = fp = fn = tn = 0
    disagreement_frames = defaultdict(list)  # track_id -> [frame, ...]
    for frame_idx, rows in predictions_by_frame.items():
        for row in rows:
            gt = labels.gaze_label_for(row["track_id"], frame_idx)
            if gt not in (GAZE_LOOKING, GAZE_NOT_LOOKING):
                continue  # unlabeled or explicitly "unsure" - excluded from scoring
            predicted = row["is_looking"]
            gt_looking = gt == GAZE_LOOKING
            if predicted and gt_looking:
                tp += 1
            elif predicted and not gt_looking:
                fp += 1
                disagreement_frames[row["track_id"]].append(frame_idx)
            elif not predicted and gt_looking:
                fn += 1
                disagreement_frames[row["track_id"]].append(frame_idx)
            else:
                tn += 1
    total_labeled = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "total_labeled": total_labeled,
        "precision": precision, "recall": recall, "false_positive_rate": fpr,
        "disagreement_ranges": {tid: frame_ranges(fs) for tid, fs in disagreement_frames.items()},
    }


def score_identity(labels: Labels) -> dict:
    person_to_tracks = defaultdict(set)
    track_to_persons = defaultdict(set)
    for seg in labels.identity_segments:
        person_to_tracks[seg.person_id].add(seg.track_id)
        track_to_persons[seg.track_id].add(seg.person_id)

    id_switches = {pid: sorted(tids) for pid, tids in person_to_tracks.items() if len(tids) > 1}
    false_merges = {}
    for tid, pids in track_to_persons.items():
        if len(pids) > 1:
            segs = sorted((s for s in labels.identity_segments if s.track_id == tid), key=lambda s: s.start_frame)
            false_merges[tid] = [{"person_id": s.person_id, "start_frame": s.start_frame, "end_frame": s.end_frame}
                                  for s in segs]
    return {
        "num_tracks": len(track_to_persons),
        "num_distinct_people": len(person_to_tracks),
        "id_switches": id_switches,
        "false_merges": false_merges,
    }


def awareness_timelines(predictions_by_frame: dict, labels: Labels) -> dict:
    """{person_id: [row, ...]} sorted by frame: every row that carries an
    awareness value, attributed to the real person its (track_id, frame)
    belongs to per the identity segments."""
    timelines = defaultdict(list)
    for frame_idx in sorted(predictions_by_frame):
        for row in predictions_by_frame[frame_idx]:
            if row.get("awareness_value") is None:
                continue
            timelines[labels.person_id_for(row["track_id"], frame_idx)].append(row)
    return dict(timelines)


def frame_time_s(predictions_by_frame: dict, frame: int) -> float | None:
    """The predictions' own clock at `frame` (any row's timestamp_s)."""
    for row in predictions_by_frame.get(frame, []):
        if row.get("timestamp_s") is not None:
            return row["timestamp_s"]
    return None


def _aware_frames(rows: list, threshold: float, min_confidence: float) -> list:
    return sorted({r["frame"] for r in rows if row_is_aware(r, threshold, min_confidence)})


def score_awareness_person(rows: list, notice, notice_time_s: float | None, threshold: float,
                           min_confidence: float, early_tolerance_s: float = 0.0) -> dict:
    """One person's outcome. `rows` are their awareness rows sorted by
    frame, `notice` their NoticeLabel. The first "aware" row is compared
    with the labeled moment: earlier by more than `early_tolerance_s` is a
    false aware (by frame alone when times are missing)."""
    first = next((r for r in rows if row_is_aware(r, threshold, min_confidence)), None)
    result = {
        "status": notice.status,
        "notice_frame": notice.frame,
        "notice_time_s": notice_time_s,
        "track_ids": sorted({r["track_id"] for r in rows}),
        "observed_frames": len({r["frame"] for r in rows}),
        "first_frame": rows[0]["frame"] if rows else None,
        "last_frame": rows[-1]["frame"] if rows else None,
        "max_awareness": max((r["awareness_value"] for r in rows), default=None),
        "first_aware_frame": first["frame"] if first else None,
        "first_aware_time_s": first.get("timestamp_s") if first else None,
        "latency_frames": None,
        "latency_s": None,
        "false_aware_ranges": [],
        "false_aware_frames": 0,
        "observed_after_notice_s": None,
    }
    if notice.status == NOTICE_UNSURE:
        result["outcome"] = EXCLUDED_UNSURE
        return result
    if not rows:
        result["outcome"] = NOT_OBSERVED
        return result

    if notice.status == NOTICE_NEVER:
        aware = _aware_frames(rows, threshold, min_confidence)
        result["outcome"] = FALSE_AWARE_NEVER if aware else CORRECT_NEVER
        result["false_aware_ranges"] = frame_ranges(aware)
        result["false_aware_frames"] = len(aware)
        return result

    # NOTICE_NOTICED
    after = [r for r in rows if r["frame"] >= notice.frame]
    if after and after[0].get("timestamp_s") is not None and after[-1].get("timestamp_s") is not None:
        result["observed_after_notice_s"] = round(after[-1]["timestamp_s"] - after[0]["timestamp_s"], 3)
    if first is not None:
        result["latency_frames"] = first["frame"] - notice.frame
        if notice_time_s is not None and first.get("timestamp_s") is not None:
            result["latency_s"] = round(first["timestamp_s"] - notice_time_s, 3)
        if result["latency_s"] is not None:
            early = result["latency_s"] < -early_tolerance_s
        else:
            early = result["latency_frames"] < 0
        if early:
            before = [r for r in rows if r["frame"] < notice.frame]
            aware = _aware_frames(before, threshold, min_confidence)
            result["outcome"] = FALSE_AWARE_EARLY
            result["false_aware_ranges"] = frame_ranges(aware)
            result["false_aware_frames"] = len(aware)
        else:
            result["outcome"] = DETECTED
        return result
    result["outcome"] = MISSED if after else NOT_OBSERVED
    return result


def score_awareness(predictions_by_frame: dict, labels: Labels, threshold: float = DEFAULT_AWARE_THRESHOLD,
                    min_confidence: float = DEFAULT_MIN_AWARE_CONFIDENCE, early_tolerance_s: float = 0.0) -> dict:
    """Per-person AW-16 outcomes for every notice label, plus the people the
    predictions have awareness for but nobody labeled yet."""
    has_awareness = any(
        row.get("awareness_value") is not None for rows in predictions_by_frame.values() for row in rows
    )
    timelines = awareness_timelines(predictions_by_frame, labels)
    people = {}
    for person_id, notice in sorted(labels.notice_labels.items()):
        notice_time_s = None
        if notice.frame is not None:
            notice_time_s = frame_time_s(predictions_by_frame, notice.frame)
            if notice_time_s is None:
                notice_time_s = notice.timestamp_s
        people[person_id] = score_awareness_person(
            timelines.get(person_id, []), notice, notice_time_s, threshold, min_confidence, early_tolerance_s
        )
    return {
        "has_awareness": has_awareness,
        "threshold": threshold,
        "min_confidence": min_confidence,
        "early_tolerance_s": early_tolerance_s,
        "people": people,
        "unlabeled_people": sorted(set(timelines) - set(labels.notice_labels)),
        "summary": summarize_awareness(people.values()),
    }


def summarize_awareness(results) -> dict:
    """Counts per outcome and latency stats over the detected people."""
    results = list(results)
    counts = {k: 0 for k in (DETECTED, MISSED, FALSE_AWARE_EARLY, FALSE_AWARE_NEVER, CORRECT_NEVER,
                             NOT_OBSERVED, EXCLUDED_UNSURE)}
    for r in results:
        counts[r["outcome"]] += 1
    noticed = counts[DETECTED] + counts[MISSED] + counts[FALSE_AWARE_EARLY]
    never = counts[CORRECT_NEVER] + counts[FALSE_AWARE_NEVER]
    false_aware = counts[FALSE_AWARE_EARLY] + counts[FALSE_AWARE_NEVER]
    latencies = [r["latency_s"] for r in results if r["outcome"] == DETECTED and r["latency_s"] is not None]
    latency_frames = [r["latency_frames"] for r in results if r["outcome"] == DETECTED]
    return {
        "counts": counts,
        "scored": noticed + never,
        "noticed_scored": noticed,
        "never_scored": never,
        "false_aware": false_aware,
        "false_aware_rate": false_aware / (noticed + never) if (noticed + never) else None,
        "detection_rate": counts[DETECTED] / noticed if noticed else None,
        "latency_s": _stats(latencies),
        "latency_frames": _stats(latency_frames),
    }


def _stats(values: list) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean": round(statistics.fmean(ordered), 3),
        "median": round(statistics.median(ordered), 3),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _ranges_str(ranges: list) -> str:
    return ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in ranges)


def _fmt(value, spec: str = ".2f", unit: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{unit}"


def print_awareness_summary(summary: dict, indent: str = "  ") -> None:
    c = summary["counts"]
    if summary["false_aware"]:
        print(f"{indent}!! FALSE AWARE: {summary['false_aware']} of {summary['scored']} scored people "
              f"({c[FALSE_AWARE_EARLY]} before their noticed moment, {c[FALSE_AWARE_NEVER]} never noticed) !!")
    else:
        print(f"{indent}false aware: 0 of {summary['scored']} scored people")
    print(f"{indent}noticed: {summary['noticed_scored']}  detected={c[DETECTED]} missed={c[MISSED]} "
          f"early={c[FALSE_AWARE_EARLY]}  detection rate={_fmt(summary['detection_rate'], '.3f')}")
    print(f"{indent}never noticed: {summary['never_scored']}  correctly never aware={c[CORRECT_NEVER]} "
          f"false aware={c[FALSE_AWARE_NEVER]}")
    if c[NOT_OBSERVED] or c[EXCLUDED_UNSURE]:
        print(f"{indent}not scored: {c[NOT_OBSERVED]} not observed, {c[EXCLUDED_UNSURE]} unsure")
    lat = summary["latency_s"]
    if lat:
        print(f"{indent}latency (detected, s): mean={lat['mean']:.2f} median={lat['median']:.2f} "
              f"min={lat['min']:.2f} max={lat['max']:.2f} (n={lat['n']})")
    elif summary["latency_frames"]:
        lf = summary["latency_frames"]
        print(f"{indent}latency (detected, frames): mean={lf['mean']} median={lf['median']} "
              f"min={lf['min']} max={lf['max']} (n={lf['n']})")


def print_awareness_report(aw: dict) -> None:
    print(f"-- Awareness vs noticed moment (AW-16; aware = value >= {aw['threshold']} "
          f"with confidence >= {aw['min_confidence']}, early tolerance {aw['early_tolerance_s']} s) --")
    if not aw["has_awareness"]:
        print("  predictions have no awareness_value (export with the full-chain script or a recorded run)")
        return
    if not aw["people"]:
        print("  No notice labels yet (use label_review_tool.py's o/O/U keys).")
        if aw["unlabeled_people"]:
            print(f"  people with awareness predictions: {', '.join(aw['unlabeled_people'])}")
        return
    print_awareness_summary(aw["summary"])
    people = aw["people"]
    order = [FALSE_AWARE_EARLY, FALSE_AWARE_NEVER, MISSED, DETECTED, CORRECT_NEVER, NOT_OBSERVED, EXCLUDED_UNSURE]
    print("  per person:")
    for outcome in order:
        for pid, r in people.items():
            if r["outcome"] != outcome:
                continue
            flag = "!! " if outcome in FALSE_AWARE else "   "
            tracks = ",".join(str(t) for t in r["track_ids"]) or "-"
            label = f"noticed@{r['notice_frame']}" if r["status"] == NOTICE_NOTICED else r["status"]
            line = f"  {flag}{pid} [{label}] tracks {tracks}: {outcome.upper()}"
            if r["first_aware_frame"] is not None:
                line += f", first aware @{r['first_aware_frame']}"
            if r["latency_frames"] is not None:
                line += f" (latency {_fmt(r['latency_s'], '+.2f', ' s')}, {r['latency_frames']:+d} frames)"
            if outcome == MISSED:
                line += (f", max awareness {_fmt(r['max_awareness'])}, observed "
                         f"{_fmt(r['observed_after_notice_s'], '.1f', ' s')} after noticing")
            if r["false_aware_ranges"]:
                line += f", aware frames: {_ranges_str(r['false_aware_ranges'])}"
            print(line)
    if aw["unlabeled_people"]:
        print(f"  not labeled yet: {', '.join(aw['unlabeled_people'])}")


AWARENESS_CSV_FIELDS = [
    "video", "person_id", "status", "notice_frame", "notice_time_s", "outcome", "track_ids",
    "first_aware_frame", "first_aware_time_s", "latency_frames", "latency_s", "max_awareness",
    "false_aware_frames", "false_aware_ranges", "observed_frames", "observed_after_notice_s",
]


def write_awareness_csv(path: Path, per_video: dict) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AWARENESS_CSV_FIELDS)
        writer.writeheader()
        for video, aw in per_video.items():
            for pid, r in aw["people"].items():
                row = {k: r.get(k) for k in AWARENESS_CSV_FIELDS}
                row.update(video=video, person_id=pid, track_ids=" ".join(str(t) for t in r["track_ids"]),
                           false_aware_ranges=_ranges_str(r["false_aware_ranges"]))
                writer.writerow(row)


def print_report(name: str, gaze: dict, identity: dict, awareness: dict | None = None) -> None:
    print(f"\n=== {name} ===")
    print("-- Gaze / awareness --")
    if gaze["total_labeled"] == 0:
        print("  No labeled frames yet (use label_review_tool.py's l/k/u keys).")
    else:
        print(f"  labeled frames: {gaze['total_labeled']}  "
              f"(TP={gaze['tp']} FP={gaze['fp']} FN={gaze['fn']} TN={gaze['tn']})")
        p, r, fpr = gaze["precision"], gaze["recall"], gaze["false_positive_rate"]
        print(f"  precision={p:.3f} recall={r:.3f} false_positive_rate={fpr:.3f}"
              if p is not None and r is not None and fpr is not None else "  precision/recall: n/a")
        if gaze["disagreement_ranges"]:
            print("  disagreement frame ranges (predicted != ground truth), by track_id:")
            for tid, ranges in gaze["disagreement_ranges"].items():
                ranges_str = ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in ranges)
                print(f"    track {tid}: {ranges_str}")
    print("-- Identity / ReID --")
    print(f"  track_ids seen: {identity['num_tracks']}  distinct real people (by person_id): "
          f"{identity['num_distinct_people']}")
    if identity["id_switches"]:
        print("  ID switches (one real person split across multiple track_ids):")
        for pid, tids in identity["id_switches"].items():
            print(f"    {pid}: tracks {tids}")
    else:
        print("  no ID switches labeled")
    if identity["false_merges"]:
        print("  false merges (one track_id covering multiple real people):")
        for tid, segs in identity["false_merges"].items():
            seg_str = ", ".join(f"{s['person_id']}@[{s['start_frame']}-{s['end_frame']}]" for s in segs)
            print(f"    track {tid}: {seg_str}")
    else:
        print("  no false merges labeled")
    if awareness is not None:
        print_awareness_report(awareness)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", help="one or more --export-jsonl files to score")
    parser.add_argument("--labels", nargs="*", default=None,
                         help="labels JSON per predictions file, same order (default: <predictions>.labels.json)")
    parser.add_argument("--report-json", default=None, help="also write the full report as JSON to this path")
    parser.add_argument("--aware-threshold", type=float, default=DEFAULT_AWARE_THRESHOLD,
                         help="awareness_value at which a person counts as 'aware' (default %(default)s)")
    parser.add_argument("--min-aware-confidence", type=float, default=DEFAULT_MIN_AWARE_CONFIDENCE,
                         help="...and the awareness_confidence it needs alongside (default %(default)s)")
    parser.add_argument("--early-tolerance-s", type=float, default=0.0,
                         help="going 'aware' at most this long before the labeled noticed moment still "
                         "counts as detected, not false aware (labeling slack; default %(default)s)")
    parser.add_argument("--awareness-csv", default=None,
                         help="also write one row per labeled person (awareness outcome) to this CSV")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.predictions):
        parser.error("--labels must have one path per predictions file if given")

    agg_gaze = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    agg_switches = 0
    agg_merges = 0
    agg_awareness = []
    awareness_by_video = {}
    full_report = {}

    for i, pred_path_str in enumerate(args.predictions):
        pred_path = Path(pred_path_str)
        labels_path = Path(args.labels[i]) if args.labels else default_labels_path(pred_path)
        if not labels_path.exists():
            print(f"\n=== {pred_path.name} ===\n  No labels file at {labels_path} yet - skipping.")
            continue

        predictions_by_frame = load_predictions(pred_path)
        labels = Labels.load_or_init(labels_path, predictions_by_frame, video=str(pred_path))

        gaze = score_gaze(predictions_by_frame, labels)
        identity = score_identity(labels)
        awareness = score_awareness(predictions_by_frame, labels, args.aware_threshold,
                                    args.min_aware_confidence, args.early_tolerance_s)
        print_report(pred_path.name, gaze, identity, awareness)
        full_report[pred_path.name] = {"gaze": gaze, "identity": identity, "awareness": awareness}
        awareness_by_video[str(pred_path)] = awareness
        agg_awareness.extend(awareness["people"].values())

        for k in ("tp", "fp", "fn", "tn"):
            agg_gaze[k] += gaze[k]
        agg_switches += len(identity["id_switches"])
        agg_merges += len(identity["false_merges"])

    if len(args.predictions) > 1:
        tp, fp, fn, tn = agg_gaze["tp"], agg_gaze["fp"], agg_gaze["fn"], agg_gaze["tn"]
        total = tp + fp + fn + tn
        print(f"\n=== TOTAL across {len(args.predictions)} videos ===")
        if total:
            precision = tp / (tp + fp) if (tp + fp) else None
            recall = tp / (tp + fn) if (tp + fn) else None
            print(f"  labeled frames: {total}  (TP={tp} FP={fp} FN={fn} TN={tn})")
            print(f"  precision={precision:.3f} recall={recall:.3f}"
                  if precision is not None and recall is not None else "  precision/recall: n/a")
        print(f"  ID switches: {agg_switches}  false merges: {agg_merges}")
        if agg_awareness:
            print("  awareness vs noticed moment:")
            print_awareness_summary(summarize_awareness(agg_awareness), indent="    ")

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(full_report, indent=2))
        print(f"\nFull report -> {args.report_json}")
    if args.awareness_csv:
        write_awareness_csv(Path(args.awareness_csv), awareness_by_video)
        print(f"Awareness per person -> {args.awareness_csv}")


if __name__ == "__main__":
    main()
