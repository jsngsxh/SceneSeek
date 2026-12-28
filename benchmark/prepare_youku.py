"""Prepare a small Youku Dense Caption experiment on the training machine."""

import argparse
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
from urllib.parse import urlencode
from zipfile import ZipFile

import av


REPOSITORY = "https://www.modelscope.cn/api/v1/datasets/os_ai/Youku_Dense_Caption/repo"
CATEGORIES = ("Life", "Science", "Culture", "Comedy")


@dataclass(frozen=True)
class Caption:
    start: int
    end: int
    text: str


def download(remote: str, target: Path) -> None:
    if target.is_file() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = REPOSITORY + "?" + urlencode({"Revision": "master", "FilePath": remote})
    temp = target.with_suffix(target.suffix + ".part")
    command = ["curl", "--fail", "--location", "--retry", "3", "--retry-all-errors", "--connect-timeout", "30",
               "--speed-time", "30", "--speed-limit", "1024",
               "--output", str(temp), url]
    if remote.endswith(".mp4"):
        command += ["--max-time", "35", "--retry-max-time", "75", "--no-progress-meter"]
    print(f"下载 {remote}", flush=True)
    if temp.exists() and temp.stat().st_size:
        result = subprocess.run(command + ["--continue-at", "-"])
        if result.returncode != 0:
            subprocess.run(command, check=True)
    else:
        subprocess.run(command, check=True)
    temp.replace(target)


def official_test_videos(category: str) -> dict[str, str]:
    params = {"Revision": "master", "Root": f"data_files/{category}/test", "Recursive": "false", "PageSize": 100}
    files = {}
    seen = set()
    page = 1
    while True:
        url = REPOSITORY + "/tree?" + urlencode({**params, "PageNumber": page})
        response = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--retry-all-errors",
                                            "--max-time", "20", "--retry-max-time", "60", url])
        data = json.loads(response)["Data"]
        paths = {item["Path"] for item in data["Files"]}
        if paths <= seen:
            if len(seen) < data.get("TotalCount", len(seen)):
                raise ValueError(f"{category} 评测文件列表分页未完成")
            return files
        seen.update(paths)
        files.update({Path(path).stem: path for path in paths if path.endswith(".mp4")})
        if len(seen) >= data.get("TotalCount", len(seen)):
            return files
        page += 1


def parse_captions(raw: dict[str, str], duration: int, minimum_ms: int = 1200) -> list[Caption]:
    entries = []
    for key, text in raw.items():
        start, end = (round(float(value) * 1000) for value in key.split("-"))
        if end > duration + 1000 or start < 0:
            continue
        end = min(end, duration)
        if end - start >= minimum_ms and text.strip():
            entries.append(Caption(start, end, text.strip()))
    # The release includes a separate description made by concatenating the whole timeline.
    return [entry for entry in entries if not (
        entry.end - entry.start >= 0.85 * duration and
        sum(other.text in entry.text for other in entries if other is not entry) >= 2
    )]


def manifest_rows(media: Path, root: Path, raw: dict, category: str, split: str,
                  examples: int | None, randomizer: random.Random, official: bool = False,
                  *, minimum_ms: int = 1200, duration_limits: tuple[int, int] | None = (58_000, 127_000)) -> list[dict]:
    with av.open(str(media)) as container:
        duration = round(container.duration / 1000) if container.duration else 0
    if duration <= 0 or (duration_limits is not None and not duration_limits[0] <= duration <= duration_limits[1]):
        return []
    annotations = parse_captions(raw, duration, minimum_ms)
    grouped: dict[str, list[Caption]] = {}
    for caption in annotations:
        key = re.sub(r"[\W_]+", "", caption.text)
        if key:
            grouped.setdefault(key, []).append(caption)
    items = list(grouped.items())
    randomizer.shuffle(items)
    rows = []
    for key, same in items[:examples]:
        ordered = sorted(same, key=lambda item: item.start)
        expected: list[list[int]] = []
        for caption in ordered:
            if expected and caption.start < expected[-1][1]:
                expected[-1][1] = max(expected[-1][1], caption.end)
            else:
                expected.append([caption.start, caption.end])
        # Different descriptions can still match the same query. Only use distinct,
        # disjoint annotated windows as weak background, leaving unlabelled time ignored.
        background = [[item.start, item.end] for other, group in items for item in group
                      if other != key and SequenceMatcher(None, key, other).ratio() <= 0.35
                      and all(item.start >= end + 250 or item.end <= start - 250 for start, end in expected)]
        text = ordered[0].text.rstrip("。？！")
        rows.append({
            "id": f"youku-{media.stem}-{len(rows) + 1}", "video": media.relative_to(root).as_posix(),
            "group_id": f"youku-{media.stem}", "split": split, "category": category,
            "duration_ms": duration, "query": f"找出{text}的片段", "expected_ms": expected,
            "annotation_complete": False, "background_ms": background,
            "annotation_source": "youku_grounding" if official else "youku_dense_caption",
        })
    return rows


def extract_video(archive: ZipFile, entry, media: Path) -> None:
    if media.exists():
        return
    temporary = media.with_suffix(".mp4.part")
    with archive.open(entry) as zipped, temporary.open("wb") as output:
        shutil.copyfileobj(zipped, output)
    temporary.replace(media)


def prepare(root: Path, categories: tuple[str, ...], per_category: int, test_per_category: int, examples: int,
            manifest_name: str = "manifest.jsonl") -> None:
    raw = root / "source"
    videos = root / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    download("annotations.json", raw / "annotations.json")
    download("benchmark_files/grounding.json", raw / "grounding.json")
    annotations = json.loads((raw / "annotations.json").read_text(encoding="utf-8"))
    grounding = json.loads((raw / "grounding.json").read_text(encoding="utf-8"))
    rows = []
    selected_ids = set()
    for category in categories:
        rng = random.Random(f"sceneseek-youku-v1:{category}")
        archive = raw / f"{category}.zip"
        download(f"data_files/{category}/val/val.zip", archive)
        before = len(selected_ids)
        with ZipFile(archive) as source:
            files = {Path(item.filename).stem: item for item in source.infolist() if item.filename.lower().endswith(".mp4")}
            eligible = sorted((files.keys() & annotations.keys()) - grounding.keys())
            rng.shuffle(eligible)
            for video_id in eligible:
                if video_id in selected_ids:
                    continue
                media = videos / f"{video_id}.mp4"
                extract_video(source, files[video_id], media)
                index = len(selected_ids) - before
                split = "dev" if index % 5 == 0 else "train"
                batch = manifest_rows(media, root, annotations[video_id], category, split, examples, rng)
                if batch:
                    rows.extend(batch)
                    selected_ids.add(video_id)
                if len(selected_ids) - before == per_category:
                    break
        if len(selected_ids) - before < per_category:
            raise ValueError(f"{category} 中可用的训练及校准视频不足 {per_category} 条")
        before = len(selected_ids)
        try:
            test_files = official_test_videos(category)
        except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{category} 官方评测列表暂不可读：{exc}", flush=True)
            test_files = {}
        official_ids = sorted(test_files.keys() & grounding.keys())
        rng.shuffle(official_ids)
        for video_id in official_ids:
            if video_id in selected_ids:
                continue
            media = videos / f"{video_id}.mp4"
            try:
                download(test_files[video_id], media)
                batch = manifest_rows(media, root, grounding[video_id], category, "test", examples, rng, official=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"跳过暂不可用的评测原片 {video_id}：{exc}", flush=True)
                continue
            if batch:
                rows.extend(batch)
                selected_ids.add(video_id)
            if len(selected_ids) - before == test_per_category:
                break
        official_count = len(selected_ids) - before
        if official_count < test_per_category:
            with ZipFile(archive) as source:
                for video_id in eligible:
                    if video_id in selected_ids:
                        continue
                    media = videos / f"{video_id}.mp4"
                    extract_video(source, files[video_id], media)
                    batch = manifest_rows(media, root, annotations[video_id], category, "test", examples, rng)
                    if batch:
                        rows.extend(batch)
                        selected_ids.add(video_id)
                    if len(selected_ids) - before == test_per_category:
                        break
        if len(selected_ids) - before < test_per_category:
            raise ValueError(f"{category} 的独立评测原片不足 {test_per_category} 条")
        print(f"{category}：{per_category} 条训练及校准原片，{test_per_category} 条评测原片"
              f"（官方定位 {official_count} 条，另留出 {test_per_category - official_count} 条）", flush=True)
    target = root / manifest_name
    temporary = target.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(target)
    print(f"{len(selected_ids)} 条原片、{len(rows)} 个中文查询，清单：{target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--per-category", type=int, default=24, help="每类训练加校准原片数")
    parser.add_argument("--test-per-category", type=int, default=6)
    parser.add_argument("--queries-per-video", type=int, default=6)
    parser.add_argument("--manifest-name", default="manifest.jsonl", help="批次根目录下的 JSONL 文件名")
    args = parser.parse_args()
    if args.per_category < 2 or min(args.test_per_category, args.queries_per_video) < 1:
        parser.error("每类至少需要两条开发原片、一条评测原片，每条至少一个查询")
    if len(set(args.categories)) != len(args.categories):
        parser.error("数据类别不可重复")
    if Path(args.manifest_name).name != args.manifest_name or not args.manifest_name.endswith(".jsonl"):
        parser.error("清单必须是批次根目录下的 JSONL 文件名")
    prepare(args.root.resolve(), tuple(args.categories), args.per_category,
            args.test_per_category, args.queries_per_video, args.manifest_name)


if __name__ == "__main__":
    main()
