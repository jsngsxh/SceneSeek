import base64
from bisect import bisect_left
from dataclasses import dataclass, replace
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import re
from time import perf_counter

from .video import Sample, label_review_sample, sample_video


DEFAULT_MODEL = "qwen3-vl:4b-instruct"
DEFAULT_PORT = 11435
WINDOW_FRAMES = 20
OVERLAP_FRAMES = 10
REVIEW_CONTEXT_MS = 2500
REVIEW_FRAME_LIMIT = 22
CONTINUITY_GAP_MS = 8000
EXPLICIT_RANGE = re.compile(r"(?:从|自)[^。！？\n]{1,40}?(?:到|至)[^。！？\n]")

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "maxItems": WINDOW_FRAMES,
            "items": {
                "type": "object",
                "properties": {
                    "start_frame": {"type": "integer"},
                    "end_frame": {"type": "integer"},
                    "reason": {"type": "string", "maxLength": 72},
                    "needs_review": {"type": "boolean"},
                },
                "required": ["start_frame", "end_frame", "reason", "needs_review"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """你是视频事件定位助手。用户的查询描述要在视频里寻找的内容。
输入是一段连续视频按原片顺序抽取的画面，左上角的 #数字是原片抽样帧编号。
结合连续画面检查查询中的对象、动作、结果及其他限制，找出当前画面范围内每次符合的事件。
查询描述某个状态变化时，在相邻画面里核对变化发生前和发生后的可见证据。若画面一开始
就处于变化后的状态，不能把持续中的状态当作又发生了一次。
连续多帧看到同一事件，只返回一段。时间上分开的多次事件各给一段。start_frame 和 end_frame 必须是输入中
实际存在的帧编号，分别指能支持该事件的最早和最晚帧。用户指定了剪辑起止范围时按其要求选帧。
查询指定从 A 到 B 时，查看 A 与 B 的画面证据，在能确认 B 发生时结束。
reason 用一句简短的中文描述实际看到的依据，避免复述查询。只有具体证据表明疑似匹配、但关键信息看不清时，
才把 needs_review 设为 true。相似但明确不符合、毫无证据、明确缺失时不返回该事件。
没有符合或疑似符合的事件时返回 {"clips":[]}。只输出符合指定结构的 JSON。"""

REVIEW_PROMPT = """逐帧复查一个视频候选。候选时间只是初筛给出的线索，可能完全错误。
先判断画面实际能看见什么，再与查询逐项核对。reason 用一两句描述可见事实和缺失的条件，
不要把查询里说的事情当成画面事实。
如果查询要某个动作的开始、完成或状态变化，核对能看出变化的时刻。画面只有事后的状态或
持续中的动作，而查询要求的开始或变化过程始终未出现，就拒绝这个候选。
查询仅要求某种画面或状态时，画面持续满足条件就是有效匹配。
主体、动作、结果、视角等任何必要条件明显不符，或找不到匹配证据，选 rejected。
具体迹象吻合、但有遮挡等原因令一个关键条件难以判断，选 uncertain。所有条件有证据，选 confirmed。
对 confirmed 或 uncertain，选择最接近原候选的一次事件，必须与候选时间有重叠。
使用候选前后的画面修正起止帧。start_frame 选事件开始或符合查询的第一帧，
end_frame 选事件结束或符合查询的最后一帧。查询指定了起止动作时选对应的帧。
start_frame 和 end_frame 只填图片左上角提供的单个英文字母。rejected 时两个都填 "none"。"""

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "maxLength": 120},
        "verdict": {"type": "string", "enum": ["confirmed", "rejected", "uncertain"]},
    },
    "required": ["reason", "verdict", "start_frame", "end_frame"],
    "additionalProperties": False,
}

CONTINUITY_PROMPT = """判断两个通过初步审核的候选在原视频中是否属于同一次活动。
仔细观察两个候选及中间的画面，核对主体、物体、动作和结果。镜头切换、短暂停顿、解释或相关准备动作，
可以是同一活动的连续上下文。一次活动明确结束、随后重新发生时，保留两段。
如果原查询要求每一次动作、具体结果或指定精确起止点，尤其要区分独立发生的事件。
只有两个候选明显属于同一次活动，且中间内容有助于看懂该活动时，选择 same_event。
如果只有一段符合查询的必要条件，另一段的证据明确不符，选择 first_only 或 second_only。
如果它们是两次独立活动、只是相似，或证据不足以确定连续性，选择 separate。
reason 用一句话陈述具体可见依据。"""

CONTINUITY_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "maxLength": 100},
        "verdict": {"type": "string", "enum": ["same_event", "first_only", "second_only", "separate"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}


class AnalysisError(RuntimeError):
    pass


@dataclass(frozen=True)
class Candidate:
    start_ms: int
    end_ms: int
    reason: str
    needs_review: bool
    window_start: int


def request_json(
    prompt: str,
    context: str,
    frames: list[tuple[int | str, Sample]],
    schema: dict,
    max_tokens: int,
    model: str,
    port: int,
) -> dict:
    content = [{"type": "text", "text": context}]
    for index, sample in frames:
        encoded = base64.b64encode(sample.jpeg).decode("ascii")
        content.extend([
            {"type": "text", "text": f"画面 #{index}，原片 {sample.time_ms} 毫秒"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
        ])
    request = {
        "model": model,
        "stream": False,
        "response_format": {"type": "json_schema", "schema": schema},
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ],
    }
    connection = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=json.dumps(request),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise AnalysisError(f"本机推理返回 HTTP {response.status} · {data.get('error', '')}")
        answer = data["choices"][0]
        if answer.get("finish_reason") == "length":
            raise AnalysisError(f"从画面 #{frames[0][0]} 开始的窗口输出超过长度限制")
        result = json.loads(answer["message"]["content"])
        if not isinstance(result, dict):
            raise ValueError("model response is not an object")
        return result
    except (OSError, HTTPException) as error:
        raise AnalysisError(f"连接本机 llama.cpp 失败 · {error}") from error
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise AnalysisError("本机模型返回了无效的片段数据") from error
    finally:
        connection.close()


def request_candidates(
    query: str,
    images: list[Sample],
    window_start: int,
    model: str,
    port: int,
) -> list[dict]:
    result = request_json(
        SYSTEM_PROMPT, f"视频检索查询：{json.dumps(query, ensure_ascii=False)}",
        list(enumerate(images, window_start)), RESPONSE_SCHEMA, 2048, model, port,
    )
    candidates = result.get("clips")
    if not isinstance(candidates, list):
        raise AnalysisError("本机模型返回了无效的片段列表")
    return candidates


def temporal_iou(left_start: int, left_end: int, right_start: int, right_end: int) -> float:
    overlap = max(0, min(left_end, right_end) - max(left_start, right_start))
    return overlap / (max(left_end, right_end) - min(left_start, right_start))


def deduplicate(candidates: list[Candidate]) -> list[Candidate]:
    preferred = sorted(candidates, key=lambda clip: (clip.needs_review, clip.start_ms - clip.end_ms))
    retained: list[Candidate] = []
    for clip in preferred:
        duplicate = any(
            clip.start_ms == existing.start_ms
            or (
                clip.window_start != existing.window_start
                and temporal_iou(clip.start_ms, clip.end_ms, existing.start_ms, existing.end_ms) >= 0.5
            )
            for existing in retained
        )
        if not duplicate:
            retained.append(clip)
    return sorted(retained, key=lambda clip: (clip.start_ms, clip.end_ms))


def review_ranges(
    clips: list[Candidate], duration_ms: int,
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for clip in clips:
        start = max(0, clip.start_ms - REVIEW_CONTEXT_MS)
        end = min(duration_ms, clip.end_ms + REVIEW_CONTEXT_MS)
        if merged and start <= merged[-1][1]:
            start, previous_end = merged.pop()
            end = max(end, previous_end)
        merged.append((start, end))
    return merged


def review_frames(
    samples: list[Sample], times: list[int], clip: Candidate,
) -> list[Sample]:
    first = bisect_left(times, clip.start_ms - REVIEW_CONTEXT_MS)
    last = bisect_left(times, clip.end_ms + REVIEW_CONTEXT_MS)
    count = last - first
    if count <= REVIEW_FRAME_LIMIT:
        return samples[first:last]

    # Keep more frames close to each cut, while still showing the middle of a long candidate.
    indices = {
        first + round(step * (count - 1) / 11)
        for step in range(12)
    }
    near_cuts = sorted(
        (index for index in range(first, last) if index not in indices),
        key=lambda index: min(abs(times[index] - clip.start_ms), abs(times[index] - clip.end_ms)),
    )
    indices.update(near_cuts[: REVIEW_FRAME_LIMIT - len(indices)])
    return [samples[index] for index in sorted(indices)]


def labeled_frames(samples: list[Sample]) -> list[tuple[str, Sample]]:
    return [(label, label_review_sample(sample, label)) for label, sample in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", samples)]


def frame_span(frames: list[tuple[str, Sample]], clip: Candidate) -> str:
    labels = [label for label, frame in frames if clip.start_ms <= frame.time_ms < clip.end_ms]
    return f"#{labels[0]} 到 #{labels[-1]}" if labels else ""


def verify_clips(
    video: Path, query: str, clips: list[Candidate], duration_ms: int,
    interval_ms: int, model: str, port: int,
) -> tuple[list[Candidate], list[dict]]:
    if not clips:
        return [], []
    samples, _ = sample_video(
        video, interval_ms, ranges=review_ranges(clips, duration_ms), label_frames=False,
    )
    times = [sample.time_ms for sample in samples]
    accepted = []
    checks = []
    for clip in clips:
        frames = labeled_frames(review_frames(samples, times, clip))
        result = {}
        if frames:
            query_text = json.dumps(query, ensure_ascii=False)
            context = f"查询：{query_text}"
            span = frame_span(frames, clip)
            if span:
                context += f"\n初筛候选范围约为 {span}。"
            label_schema = {"type": "string", "enum": [label for label, _ in frames] + ["none"]}
            schema = {
                **REVIEW_SCHEMA,
                "properties": {**REVIEW_SCHEMA["properties"], "start_frame": label_schema, "end_frame": label_schema},
            }
            result = request_json(REVIEW_PROMPT, context, frames, schema, 384, model, port)
        verdict = result.get("verdict")
        reason = result.get("reason")
        start_frame = result.get("start_frame")
        end_frame = result.get("end_frame")
        check = {"candidate_start_ms": clip.start_ms, "candidate_end_ms": clip.end_ms}

        if verdict == "rejected" and isinstance(reason, str) and reason.strip():
            checks.append({**check, "verdict": verdict, "reason": reason.strip()})
            continue

        available = dict(frames)
        if (
            verdict in ("confirmed", "uncertain")
            and isinstance(reason, str) and reason.strip()
            and isinstance(start_frame, str) and isinstance(end_frame, str)
            and start_frame in available and end_frame in available and start_frame <= end_frame
        ):
            start_ms = available[start_frame].time_ms
            end_ms = min(duration_ms, available[end_frame].time_ms + max(1, interval_ms // 2))
            if start_ms < clip.end_ms and end_ms > clip.start_ms:
                accepted.append(Candidate(start_ms, end_ms, reason.strip(), verdict == "uncertain", clip.window_start))
                checks.append({**check, "verdict": verdict, "reason": reason.strip(),
                               "start_ms": start_ms, "end_ms": end_ms})
                continue

        reason = "候选复核未能给出有效的起止位置，需要人工确认。"
        accepted.append(replace(clip, needs_review=True, reason=reason))
        checks.append({
            **check, "verdict": "uncertain", "reason": reason,
            "model_verdict": verdict, "model_start_frame": start_frame, "model_end_frame": end_frame,
        })
    return deduplicate(accepted), checks


def reconcile_clips(
    video: Path, query: str, clips: list[Candidate], duration_ms: int, model: str, port: int,
) -> tuple[list[Candidate], list[dict]]:
    confirmed = [clip for clip in clips if not clip.needs_review]
    adjoining = [
        replace(left, end_ms=max(left.end_ms, right.end_ms))
        for left, right in zip(confirmed, confirmed[1:])
        if right.start_ms - left.end_ms <= CONTINUITY_GAP_MS
    ]
    if not adjoining:
        return clips, []
    samples, _ = sample_video(
        video, 500, ranges=review_ranges(adjoining, duration_ms), label_frames=False,
    )
    times = [sample.time_ms for sample in samples]
    retained = [confirmed[0]]
    checks = []
    bounded_query = EXPLICIT_RANGE.search(query) is not None
    for right in confirmed[1:]:
        left = retained[-1]
        if right.start_ms - left.end_ms > CONTINUITY_GAP_MS:
            retained.append(right)
            continue

        union = replace(left, end_ms=max(left.end_ms, right.end_ms))
        overlap = min(left.end_ms, right.end_ms) - right.start_ms
        shorter = min(left.end_ms - left.start_ms, right.end_ms - right.start_ms)
        if not bounded_query and right.start_ms - left.start_ms <= 750 and overlap >= 0.75 * shorter:
            longer = max((left, right), key=lambda clip: clip.end_ms - clip.start_ms)
            reason = longer.reason
            verdict = "same_event"
        else:
            frames = labeled_frames(review_frames(samples, times, union))
            first_span = frame_span(frames, left)
            second_span = frame_span(frames, right)
            if not first_span or not second_span:
                retained.append(right)
                continue
            query_text = json.dumps(query, ensure_ascii=False)
            context = f"查询：{query_text}\n第一个候选是 {first_span}。第二个候选是 {second_span}。"
            schema = CONTINUITY_SCHEMA
            if bounded_query:
                context += (
                    "\n这句查询给出了要保留的起止范围。若两段属于同一事件，选起止更接近查询的一段。"
                    "用户指定的终点之后即使还是同一事件，也不要并入。证据不足时选 separate。"
                )
                schema = {
                    **CONTINUITY_SCHEMA,
                    "properties": {
                        **CONTINUITY_SCHEMA["properties"],
                        "verdict": {"type": "string", "enum": ["first_only", "second_only", "separate"]},
                    },
                }
            result = request_json(CONTINUITY_PROMPT, context, frames, schema, 256, model, port)
            verdict = result.get("verdict")
            reason = result.get("reason")

        if (
            verdict not in ("same_event", "first_only", "second_only", "separate")
            or (bounded_query and verdict == "same_event")
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            verdict = "separate"
            reason = "连续性核对缺少足够的可见依据。"
        if verdict == "same_event":
            retained[-1] = replace(union, reason=reason.strip())
        elif verdict == "second_only":
            retained[-1] = right
        elif verdict != "first_only":
            retained.append(right)
        checks.append({
            "first_ms": [left.start_ms, left.end_ms],
            "second_ms": [right.start_ms, right.end_ms],
            "verdict": verdict,
            "reason": reason.strip(),
        })

    retained.extend(clip for clip in clips if clip.needs_review)
    return sorted(retained, key=lambda clip: (clip.start_ms, clip.end_ms)), checks


def find_clips(
    video: Path,
    query: str,
    *,
    model: str = DEFAULT_MODEL,
    port: int = DEFAULT_PORT,
    interval_ms: int = 1000,
    verify: bool = True,
) -> dict:
    started_at = perf_counter()
    samples, duration_ms = sample_video(video, interval_ms)
    candidates: list[Candidate] = []
    window_count = 0
    for start in range(0, len(samples), WINDOW_FRAMES - OVERLAP_FRAMES):
        images = samples[start : start + WINDOW_FRAMES]
        window_count += 1
        for raw in request_candidates(query, images, start, model, port):
            if not isinstance(raw, dict):
                raise AnalysisError("模型返回的候选不是对象")
            start_frame = raw.get("start_frame")
            end_frame = raw.get("end_frame")
            reason = raw.get("reason")
            needs_review = raw.get("needs_review")
            if (
                type(start_frame) is not int
                or type(end_frame) is not int
                or not start <= start_frame <= end_frame < start + len(images)
                or not isinstance(reason, str)
                or not reason.strip()
                or type(needs_review) is not bool
            ):
                raise AnalysisError(f"模型在画面 #{start} 起的窗口返回了无效候选")
            start_ms = samples[start_frame].time_ms
            last_time_ms = samples[end_frame].time_ms
            end_ms = min(duration_ms, last_time_ms + interval_ms // 2)
            if end_frame + 1 < len(samples):
                end_ms = min(end_ms, samples[end_frame + 1].time_ms)
            candidates.append(Candidate(start_ms, end_ms, reason.strip(), needs_review, start))
        if start + len(images) == len(samples):
            break

    final_candidates = deduplicate(candidates)
    verification = None
    if verify:
        review_started_at = perf_counter()
        review_interval_ms = min(interval_ms, 250)
        final_candidates, checks = verify_clips(
            video, query, final_candidates, duration_ms, review_interval_ms, model, port,
        )
        final_candidates, continuity_checks = reconcile_clips(
            video, query, final_candidates, duration_ms, model, port,
        )
        verification = {
            "sampling_interval_ms": review_interval_ms,
            "analysis_ms": round((perf_counter() - review_started_at) * 1000),
            "checks": checks,
            "continuity_checks": continuity_checks,
        }

    clips = [
        {
            "clip_id": f"clip-{index:03d}",
            "start_ms": clip.start_ms,
            "end_ms": clip.end_ms,
            "reason": clip.reason,
            "needs_review": clip.needs_review,
        }
        for index, clip in enumerate(final_candidates, 1)
    ]
    if not clips:
        status = "no_match"
    elif all(clip["needs_review"] for clip in clips):
        status = "needs_review"
    else:
        status = "matches_found"
    result = {
        "status": status,
        "query": query,
        "video_duration_ms": duration_ms,
        "model": model,
        "analysis_ms": round((perf_counter() - started_at) * 1000),
        "sampling_interval_ms": interval_ms,
        "window_count": window_count,
        "clips": clips,
    }
    if verification is not None:
        result["verification"] = verification
    return result
