from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Sample:
    time_ms: int
    jpeg: bytes


def encode_frame(image: Image.Image, label: str = "", font=None) -> bytes:
    if label:
        draw = ImageDraw.Draw(image)
        box = draw.textbbox((6, 5), label, font=font)
        draw.rectangle((0, 0, box[2] + 6, box[3] + 5), fill="black")
        draw.text((6, 5), label, fill="white", font=font)
    with BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=83)
        return buffer.getvalue()


def label_review_sample(sample: Sample, label: str) -> Sample:
    with Image.open(BytesIO(sample.jpeg)) as image:
        return Sample(sample.time_ms, encode_frame(image, f"#{label}", ImageFont.load_default(size=21)))


def timed_frames(source, stream):
    previous = None
    for packet in source.demux(stream):
        # Ogg Theora represents repeated frames with empty packets that carry a timestamp.
        if stream.codec_context.name == "theora" and packet.size == 0 and packet.pts is not None:
            if previous is not None:
                yield previous, packet.pts, packet.time_base, packet.duration
            continue
        for frame in packet.decode():
            previous = frame
            yield frame, frame.pts, frame.time_base, frame.duration


def sample_video(
    path: Path,
    interval_ms: int,
    ranges: list[tuple[int, int]] | None = None,
    *,
    label_frames: bool = True,
) -> tuple[list[Sample], int]:
    """Sample the source timeline, optionally inside sorted, non-overlapping ranges."""
    samples = []
    next_sample_ms = 0
    range_index = 0
    with av.open(str(path)) as source:
        if not source.streams.video:
            raise ValueError("文件没有视频轨道")
        stream = source.streams.video[0]
        if stream.time_base is None:
            raise ValueError("无法读取视频时间基准")
        video_start = (stream.start_time or 0) * stream.time_base
        origin = (
            video_start if source.start_time is None
            else Fraction(source.start_time, av.time_base)
        )
        end_ms = 0
        for frame, pts, time_base, duration in timed_frames(source, stream):
            if pts is None or time_base is None:
                continue
            time_ms = round((pts * time_base - origin) * 1000)
            frame_ms = round((duration or 0) * time_base * 1000)
            end_ms = max(end_ms, time_ms + max(1, frame_ms))
            if time_ms < next_sample_ms:
                continue
            if ranges is not None:
                while range_index < len(ranges) and time_ms >= ranges[range_index][1]:
                    range_index += 1
                if range_index == len(ranges) or time_ms < ranges[range_index][0]:
                    continue
            image = frame.to_image()
            if frame.rotation:
                image = image.rotate(frame.rotation, expand=True)
            image.thumbnail((448, 448))
            label = f"#{len(samples)} | {time_ms / 1000:.3f}s" if label_frames else ""
            samples.append(Sample(time_ms, encode_frame(image, label)))
            next_sample_ms = (time_ms // interval_ms + 1) * interval_ms
        if stream.duration is not None:
            stream_end = video_start - origin + stream.duration * stream.time_base
            end_ms = max(end_ms, round(stream_end * 1000))
        if source.duration is not None:
            end_ms = max(end_ms, round(source.duration * 1000 / av.time_base))
    if not samples and ranges is None:
        raise ValueError("没有解码出带时间戳的画面")
    return samples, end_ms
