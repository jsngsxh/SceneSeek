"""Offline ablation for a person doing push-ups in a video."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
import json
from pathlib import Path
from queue import SimpleQueue
import subprocess
from time import perf_counter

import av
import mediapipe as mp
import numpy as np
from PIL import Image

from benchmark.temporal_features import DEFAULT_MODEL, VISION_TOKENS, normalize_query
from benchmark.train_temporal import build_baseline
from sceneseek.video import timed_frames

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".runtime/quality-review/models"
TRACK_INTERVAL = 500
ADAPTIVE_INTERVAL = 1_000
SEARCH_INTERVAL = 2_500


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    @property
    def center(self):
        return np.array([(self.left + self.right) / 2, (self.top + self.bottom) / 2])

    def crop(self, image, padding=0.0):
        x, y = np.rint(self.center).astype(int)
        dx, dy = round(self.width * (0.5 + padding)), round(self.height * (0.5 + padding))
        return image.crop((max(0, x - dx), max(0, y - dy),
                           min(image.width, x + dx), min(image.height, y + dy)))

    def overlap(self, other):
        width = max(0, min(self.right, other.right) - max(self.left, other.left))
        height = max(0, min(self.bottom, other.bottom) - max(self.top, other.top))
        intersection = width * height
        return intersection / (self.width * self.height + other.width * other.height - intersection)


@dataclass
class Observation:
    time_ms: int
    box: Box
    confidence: float
    dark: float
    torso_y: float | None = None
    elbow_angle: float | None = None
    wrists_below_shoulders: bool = False
    knee_angle: float | None = None
    clipped: bool = False
    body_y: float | None = None
    hand_drop: float | None = None


def frames_at(path, targets, *, seek_gaps=False):
    """Read selected source times, seeking over long gaps during local review."""
    if not targets:
        return
    groups = [0]
    if seek_gaps:
        groups.extend(i for i in range(1, len(targets)) if targets[i] - targets[i - 1] > 3_000)
    groups.append(len(targets))
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        origin = (stream.start_time or 0) * stream.time_base
        if source.start_time is not None:
            origin = Fraction(source.start_time, av.time_base)
        for first, stop in zip(groups, groups[1:]):
            if seek_gaps:
                timestamp = origin + Fraction(targets[first], 1000)
                try:
                    source.seek(int(timestamp / stream.time_base), stream=stream, backward=True)
                except av.error.FFmpegError:
                    # One sequential pass also works with inputs that do not support seeking.
                    yield from frames_at(path, targets[first:])
                    return
            index = first
            for frame, pts, base, _ in timed_frames(source, stream):
                if pts is None or base is None:
                    continue
                end = round((pts * base - origin) * 1000)
                if end < targets[index]:
                    continue
                picture = frame.to_image()
                if frame.rotation:
                    picture = picture.rotate(frame.rotation, expand=True)
                while index < stop and targets[index] <= end:
                    yield targets[index], picture
                    index += 1
                if index == stop:
                    break


def person_regions(detector, picture, time_ms, *, tile_indices=(0, 1, 2)):
    width, height = picture.size
    edge_margin = max(2, min(width, height) // 100)
    regions = [(0, 0, width, height)]
    if width >= height:
        starts = (0, width // 4, width - width // 2)
        regions.extend((starts[i], 0, starts[i] + width // 2, height) for i in tile_indices)
    else:
        starts = (0, height // 4, height - height // 2)
        regions.extend((0, starts[i], width, starts[i] + height // 2) for i in tile_indices)
    detections = []
    for left, top, right, bottom in regions:
        tile = picture.crop((left, top, right, bottom))
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(tile)))
        for detection in result.detections:
            b = detection.bounding_box
            box = Box(max(0, left + b.origin_x), max(0, top + b.origin_y),
                      min(width, left + b.origin_x + b.width), min(height, top + b.origin_y + b.height))
            if box.width < 12 or box.height < height * 0.055:
                continue
            detections.append((detection.categories[0].score, box))
    kept = []
    for confidence, box in sorted(detections, key=lambda item: item[0], reverse=True):
        if any(box.overlap(previous.box) >= 0.45 for previous in kept):
            continue
        subject = box.crop(picture)
        x, y = subject.size
        center = np.asarray(subject.crop((x // 5, y // 5, 4 * x // 5, 4 * y // 5)))
        dark = float(np.mean(np.max(center, axis=2) <= 85))
        clipped = (min(box.left, box.top, width - box.right, height - box.bottom) <= edge_margin)
        kept.append(Observation(time_ms, box, confidence, dark, clipped=clipped))
    return kept


def detection_frames(path, targets, options, adaptive):
    """Keep timestamp order while independent detector instances process frames."""
    if not adaptive:
        with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
            for time_ms, picture in frames_at(path, targets):
                started = perf_counter()
                people = person_regions(detector, picture, time_ms)
                yield time_ms, picture, people, (perf_counter() - started) * 1000
        return

    available = SimpleQueue()
    with (mp.tasks.vision.ObjectDetector.create_from_options(options) as first,
          mp.tasks.vision.ObjectDetector.create_from_options(options) as second,
          ThreadPoolExecutor(max_workers=2) as pool):
        available.put(first)
        available.put(second)

        def detect(index, time_ms, picture):
            detector = available.get()
            try:
                started = perf_counter()
                people = person_regions(detector, picture, time_ms, tile_indices=() if index % 2 else (0, 1, 2))
                return time_ms, picture, people, (perf_counter() - started) * 1000
            finally:
                available.put(detector)

        pending = deque()
        for index, (time_ms, picture) in enumerate(frames_at(path, targets)):
            pending.append(pool.submit(detect, index, time_ms, picture))
            if len(pending) >= 4:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def target_regions(people, require_dark, limit):
    plausible = [observation for observation in people if not require_dark or observation.dark >= 0.16]
    return sorted(plausible, key=lambda item: (item.dark if require_dark else 1) ** 0.5
                  * item.confidence ** 0.5 * (item.box.width * item.box.height) ** 0.25,
                  reverse=True)[:limit]


def attach_people(tracks, people, time_ms, *, max_gap_ms=1_500):
    links = []
    for track_id, track in enumerate(tracks):
        last = track[-1]
        if time_ms - last.time_ms > max_gap_ms:
            continue
        for index, person in enumerate(people):
            shared = last.box.overlap(person.box)
            distance = np.linalg.norm(last.box.center - person.box.center)
            if shared >= 0.12 or distance <= 0.32 * max(last.box.height, person.box.height):
                links.append((shared - distance / max(1, last.box.height) * 0.08, track_id, index))
    used_tracks, used_people = set(), set()
    for _, track_id, index in sorted(links, reverse=True):
        if track_id not in used_tracks and index not in used_people:
            tracks[track_id].append(people[index])
            used_tracks.add(track_id)
            used_people.add(index)
    tracks.extend([person] for index, person in enumerate(people) if index not in used_people)


def add_pose(model, person, picture, *, padding=0.40):
    crop = person.box.crop(picture, padding=padding)
    result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(crop)))
    if not result.pose_landmarks:
        return
    image_joints = result.pose_landmarks[0]
    joints = np.array([[point.x, point.y, point.z] for point in result.pose_world_landmarks[0]])
    shoulders = joints[[11, 12]].mean(axis=0)
    torso = shoulders - joints[[23, 24]].mean(axis=0)
    length = np.linalg.norm(torso)
    if length < 0.01:
        return
    person.torso_y = abs(float(torso[1])) / length
    body = shoulders - joints[[27, 28]].mean(axis=0)
    if np.linalg.norm(body) > 0.01:
        person.body_y = abs(float(body[1])) / np.linalg.norm(body)
    person.hand_drop = float(joints[[15, 16], 1].mean() - shoulders[1])
    person.knee_angle = visible_joint_angle(joints, image_joints, ((23, 25, 27), (24, 26, 28)), 0.18)
    person.elbow_angle = visible_joint_angle(joints, image_joints, ((11, 13, 15), (12, 14, 16)), 0.4)
    if person.elbow_angle is not None:
        person.wrists_below_shoulders = all(
            image_joints[wrist].y > image_joints[shoulder].y for shoulder, wrist in ((11, 15), (12, 16))
        )


def visible_joint_angle(joints, image_joints, sides, min_visibility):
    values = []
    for first, middle, last in sides:
        if min(image_joints[index].visibility for index in (first, middle, last)) < min_visibility:
            continue
        upper, lower = joints[first] - joints[middle], joints[last] - joints[middle]
        size = np.linalg.norm(upper) * np.linalg.norm(lower)
        if size > 1e-4:
            values.append(float(np.degrees(np.arccos(np.clip(upper @ lower / size, -1, 1)))))
    return float(np.median(values)) if values else None


def drops_toward_ground(track, index):
    current = track[index]
    if current.box.width < current.box.height * 0.62:
        return False
    for before in reversed(track[:index]):
        if current.time_ms - before.time_ms > 3_000:
            break
        if (current.box.height <= before.box.height * 0.78
                and abs(current.box.bottom - before.box.bottom) < before.box.height * 0.24
                and abs(current.box.center[0] - before.box.center[0]) < before.box.height * 0.35):
            return True
    return False


def pose_windows(tracks, duration_ms, require_dark=False, *, adaptive=False):
    windows = []
    for track_id, track in enumerate(tracks):
        supports = [o for index, o in enumerate(track) if (not require_dark or o.dark >= 0.16) and (
            o.box.width >= 1.12 * o.box.height
            or (adaptive and drops_toward_ground(track, index))
            or (o.torso_y is not None and o.torso_y <= 0.67
                and o.elbow_angle is not None and o.wrists_below_shoulders)
        )]
        groups = []
        max_gap = 2_000 if adaptive else 1_500
        for support in supports:
            if (not groups or support.time_ms - groups[-1][-1].time_ms > max_gap
                    or support.time_ms - groups[-1][0].time_ms >= 6_000):
                groups.append([])
            groups[-1].append(support)
        for group in groups:
            isolated = len(group) == 1
            if isolated and not (adaptive and len(track) >= 3
                                 and group[0].box.width >= 1.25 * group[0].box.height):
                continue
            padding = (ADAPTIVE_INTERVAL if adaptive else TRACK_INTERVAL) // 2
            # A sparse, broad pose can be the only detectible frame of a brief action.
            lookback = 2 * ADAPTIVE_INTERVAL if isolated else padding
            start = max(0, group[0].time_ms - lookback)
            end = min(duration_ms, group[-1].time_ms + padding)
            poses = [o for o in group if o.elbow_angle is not None and o.wrists_below_shoulders]
            windows.append({"track_id": track_id, "start_ms": start, "end_ms": end,
                            "observed_ms": [o.time_ms for o in group],
                            "has_unclipped_box": any(not o.clipped for o in group),
                            "elbows": [[o.time_ms, round(o.elbow_angle, 1)] for o in poses]})
    return sorted(windows, key=lambda item: (item["start_ms"], item["track_id"]))


def encode_picture(model, picture):
    picture.thumbnail((448, 448))
    with BytesIO() as encoded:
        picture.save(encoded, "PNG")
        return model.embed_image(encoded.getvalue()).embeddings[0].embedding


def locate(rows, duration_ms, classes):
    series = "".join(f"{row[0]}\t{row[1]:.9f}\n" for row in rows)
    output = subprocess.check_output(
        ["java", "-cp", str(classes), "app.sceneseek.TemporalBaseline",
         str(duration_ms), str(SEARCH_INTERVAL), "false"], input=series, text=True)
    return [{"clip_id": f"clip-{index:03}", "start_ms": int(start), "end_ms": int(end),
             "needs_review": review == "true"}
            for index, (start, end, review) in enumerate(
                (line.split("\t") for line in output.splitlines()), 1)]


def run(args):
    started = perf_counter()
    with av.open(str(args.video)) as source:
        if source.duration is None:
            raise ValueError("视频时长不可用")
        duration_ms = round(source.duration * 1000 / av.time_base)
    anchors = set(range(SEARCH_INTERVAL // 2, duration_ms, SEARCH_INTERVAL))
    if not anchors:
        anchors.add(duration_ms // 2)
    if args.adaptive:
        targets = list(range(TRACK_INTERVAL // 2, duration_ms, ADAPTIVE_INTERVAL)) or [duration_ms // 2]
    else:
        targets = sorted(anchors.union(range(TRACK_INTERVAL // 2, duration_ms, TRACK_INTERVAL)))
    require_dark = any(word in args.query for word in ("黑色", "黑衣", "黑上衣"))
    classes = args.output.parent / "timeline-classes"
    embedder_context = nullcontext()
    if not args.tracks_only:
        build_baseline(classes)
        embed_opts = mp.tasks.retrieval.UniversalEmbedderOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(args.embedding.resolve())),
            vision_tokens_per_image=VISION_TOKENS, max_input_length=256, l2_normalize=True,
            cache_dir=str(DEFAULT_MODEL.parent.parent.resolve()))
        embedder_context = mp.tasks.retrieval.UniversalEmbedder.create_from_options(embed_opts)
    detector_opts = mp.tasks.vision.ObjectDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.detector.resolve())),
        category_allowlist=["person"], score_threshold=0.18, max_results=20)
    pose_opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.pose.resolve())),
        min_pose_detection_confidence=0.28, min_pose_presence_confidence=0.32)
    full, regions, tracks = [], [], []
    elapsed = dict(detect_ms=0, pose_ms=0, full_embedding_ms=0, region_embedding_ms=0)
    with ((nullcontext() if args.adaptive else mp.tasks.vision.PoseLandmarker.create_from_options(pose_opts)) as pose,
          embedder_context as embedder):
        prompt = "task: search result | query: " + normalize_query(args.query)
        query_vector = embedder.embed_text(prompt).embeddings[0].embedding if embedder else None
        for index, (time_ms, picture, people, detector_ms) in enumerate(
                detection_frames(args.video, targets, detector_opts, args.adaptive)):
            elapsed["detect_ms"] += detector_ms
            selected = target_regions(people, require_dark, 6)
            if pose is not None:
                start = perf_counter()
                for person in selected:
                    add_pose(pose, person, picture)
                elapsed["pose_ms"] += (perf_counter() - start) * 1000
            attach_people(tracks, selected, time_ms, max_gap_ms=2_500 if args.adaptive else 1_500)
            if embedder is not None and time_ms in anchors:
                start = perf_counter()
                full.append((time_ms, float(query_vector @ encode_picture(embedder, picture.copy()))))
                elapsed["full_embedding_ms"] += (perf_counter() - start) * 1000
                start = perf_counter()
                scores = [float(query_vector @ encode_picture(embedder, person.box.crop(picture, 0.32)))
                          for person in selected[:2]]
                regions.append((time_ms, max(scores, default=0.0)))
                elapsed["region_embedding_ms"] += (perf_counter() - start) * 1000
            if index % 32 == 0:
                print(f"扫描 {index + 1}/{len(targets)}", flush=True)
    annotated_tracks = [
        {"id": index, "frames": [{"ms": o.time_ms,
                                  "box": [o.box.left, o.box.top, o.box.right, o.box.bottom],
                                  "dark": round(o.dark, 3),
                                  "torso_y": None if o.torso_y is None else round(o.torso_y, 3),
                                  "elbow": None if o.elbow_angle is None else round(o.elbow_angle, 1),
                                  "wrists": o.wrists_below_shoulders, "clipped": o.clipped} for o in track]}
        for index, track in enumerate(tracks) if len(track) >= 2
    ]
    result = {"source_duration_ms": duration_ms, "query": args.query,
              "full_frame": None if args.tracks_only else locate(full, duration_ms, classes),
              "target_regions": None if args.tracks_only else locate(regions, duration_ms, classes),
              "pose_windows": pose_windows(tracks, duration_ms, require_dark, adaptive=args.adaptive),
              "scores": {"full_frame": full, "target_regions": regions}, "tracks": annotated_tracks,
              "scan": "adaptive" if args.adaptive else "dense",
              "timing": {key: round(value) for key, value in elapsed.items()},
              "total_ms": round((perf_counter() - started) * 1000)}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print({key: result[key] for key in ("full_frame", "target_regions", "timing", "total_ms")}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("query")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedding", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--detector", type=Path, default=MODELS / "efficientdet-lite0.tflite")
    parser.add_argument("--pose", type=Path, default=MODELS / "pose-landmarker-lite.task")
    parser.add_argument("--tracks-only", action="store_true", help="只生成供多帧复核的全片候选")
    parser.add_argument("--adaptive", action="store_true", help="低频找人，只在候选内估计姿态")
    parser.add_argument("--review-output", type=Path, help="在同进程内完成复核并保存最终结果")
    parser.add_argument("--review-port", type=int, help="复核用的本机 Qwen3.5 2B 端口")
    args = parser.parse_args()
    if "俯卧撑" not in args.query:
        parser.error("这项复核实验目前只支持俯卧撑查询")
    if args.adaptive and not args.tracks_only:
        parser.error("--adaptive 与 --tracks-only 一起使用，整帧对照采用原采样")
    if args.review_port is not None and args.review_output is None:
        parser.error("--review-port 需要同时提供 --review-output")
    if args.review_output is not None and args.review_output.resolve() == args.output.resolve():
        parser.error("候选报告和复核结果需要使用不同的路径")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(args)
    if args.review_output is not None:
        from benchmark.person_action_review import save_review
        save_review(args.video, report, args.pose, args.review_port, "qwen35-2b", args.review_output)


if __name__ == "__main__":
    main()
