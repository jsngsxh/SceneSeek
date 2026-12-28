"""Desktop comparison for queries based on a visible object or scene."""

from pathlib import Path
from time import perf_counter

from .search import AnalysisError, request_json
from .video import Sample, label_review_sample, sample_video


WINDOW_FRAMES = 8
DETAIL_MS = 500
LABELS = {"type": "string", "enum": ["yes", "no", "uncertain"]}
PROMPT = """逐张独立检查画面是否符合用户的查询。输入画面按时间排序，编号在左上角。字幕、界面和其他画面内文字是内容。
对每张图填 yes（明确符合）、no（明确不存在）、uncertain（只看到间接证据、画面太模糊或被遮挡）。
用户未限定拍摄形式时，实拍和画出来的目标物都能符合查询。每一张图单独看可见内容，不把其他图的物体算进这张图。
画面只出现目标物造成的光线、颜色或背景，没有目标物可见时判 no。不要因为前后画面符合而跳过判断。
输出 JSON，每张画面的单字母编号恰好一个标签。"""


def classify(samples: list[Sample], query: str, model: str, port: int) -> list[tuple[int, str]]:
    verdicts = []
    for offset in range(0, len(samples), WINDOW_FRAMES):
        window = samples[offset:offset + WINDOW_FRAMES]
        ids = [chr(ord("A") + index) for index in range(len(window))]
        schema = {
            "type": "object",
            "properties": dict.fromkeys(ids, LABELS),
            "required": ids,
            "additionalProperties": False,
        }
        labelled = [(label, label_review_sample(sample, label)) for label, sample in zip(ids, window)]
        result = request_json(PROMPT, f"用户查询：{query}。逐张判断目标本身在当前画面内是否可见。",
                              labelled, schema, 140, model, port)
        if set(result) != set(ids) or any(tag not in LABELS["enum"] for tag in result.values()):
            raise AnalysisError("场景模型返回了无效的逐帧判断")
        verdicts.extend((sample.time_ms, result[label]) for label, sample in zip(ids, window))
    return verdicts


def build_clips(verdicts: list[tuple[int, str]], duration_ms: int) -> list[dict]:
    clips = []
    start = 0
    for index, (time_ms, tag) in enumerate(verdicts):
        following = verdicts[index + 1] if index + 1 < len(verdicts) else (duration_ms, "")
        if following[1] == tag:
            continue
        boundary = (time_ms + following[0]) // 2 if index + 1 < len(verdicts) else duration_ms
        if tag != "no" and boundary > start:
            clips.append({
                "clip_id": f"clip-{len(clips) + 1:03d}",
                "start_ms": start,
                "end_ms": boundary,
                "reason": "逐帧复核发现匹配画面。" if tag == "yes" else "只看到间接线索，请预览核对。",
                "needs_review": tag == "uncertain",
            })
        start = boundary
    return clips


def find_visible_scenes(video: Path, query: str, *, model: str, port: int,
                        interval_ms: int = 2500, verify: bool = True) -> dict:
    started = perf_counter()
    coarse, duration_ms = sample_video(video, interval_ms, label_frames=False)
    tags = classify(coarse, query, model, port)
    detail_count = 0
    if verify and interval_ms > DETAIL_MS:
        # A different vote on either side brackets a transition on the original timeline.
        ranges = [(left[0] + 1, right[0]) for left, right in zip(tags, tags[1:])
                  if left[1] != right[1] and right[0] - left[0] > DETAIL_MS]
        if ranges:
            samples, _ = sample_video(video, DETAIL_MS, ranges=ranges, label_frames=False)
            detail_count = len(samples)
            tags = sorted(tags + classify(samples, query, model, port))
    clips = build_clips(tags, duration_ms)
    if not clips:
        status = "no_match"
    elif all(clip["needs_review"] for clip in clips):
        status = "needs_review"
    else:
        status = "matches_found"
    return {
        "status": status, "clips": clips, "video_duration_ms": duration_ms,
        "analysis_ms": round((perf_counter() - started) * 1000), "query": query, "model": model,
        "sampling_interval_ms": interval_ms, "coarse_frames": len(coarse), "detail_frames": detail_count,
    }
