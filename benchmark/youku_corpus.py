"""Inventory and encode the official Youku corpus without keeping all videos on disk."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from zipfile import ZipFile

from benchmark.prepare_youku import REPOSITORY, download, extract_video, manifest_rows
from benchmark.temporal_features import DEFAULT_MODEL, extract

CATEGORIES = ("Agriculture", "Children", "Comedy", "Culture", "Fashion", "Film",
              "Finance", "Life", "Science", "Shows", "Sports")
GIB = 1024 ** 3


def list_files(root):
    files = {}
    for page in range(1, 1001):
        params = urlencode(dict(Revision="master", Root=root, Recursive="false", PageSize=100, PageNumber=page))
        payload = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "30",
                                           f"{REPOSITORY}/tree?{params}"])
        data = json.loads(payload)["Data"]
        previous = len(files)
        for entry in data["Files"]:
            files[entry["Path"]] = entry
        if len(files) >= data.get("TotalCount", len(files)):
            return list(files.values())
        if len(files) == previous:
            break
    raise ValueError(f"分包目录分页未完成：{root}")


def inventory():
    pairs = [(name, split) for name in CATEGORIES for split in ("train", "val", "test")]

    def collect(pair):
        category, split = pair
        suffix = ".mp4" if split == "test" else ".zip"
        return [{"path": item["Path"], "bytes": item["Size"], "sha256": item.get("Sha256", ""),
                 "category": category, "split": {"val": "dev"}.get(split, split)}
                for item in list_files(f"data_files/{category}/{split}") if item["Path"].lower().endswith(suffix)]

    with ThreadPoolExecutor(max_workers=8) as executor:
        buckets = list(executor.map(collect, pairs))
    if any(not bucket and split != "test" for (_, split), bucket in zip(pairs, buckets)):
        raise ValueError("至少一个官方训练或校准分包目录为空")
    items = [item for bucket in buckets for item in bucket]
    return {"revision": "master", "items": items,
            "bytes_by_split": {split: sum(row["bytes"] for row in items if row["split"] == split)
                               for split in ("train", "dev", "test")}}


def verified(item, target):
    if not item["bytes"] or target.stat().st_size != item["bytes"]:
        raise ValueError(f"文件大小与目录不一致：{item['path']}")
    if item["sha256"]:
        with target.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"SHA-256 校验失败：{item['path']}")


def save_json(path, value):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def process(root, plan, args):
    reference = root / "source"
    download("annotations.json", reference / "annotations.json")
    download("benchmark_files/grounding.json", reference / "grounding.json")
    annotations = json.loads((reference / "annotations.json").read_text(encoding="utf-8"))
    grounding = json.loads((reference / "grounding.json").read_text(encoding="utf-8"))
    direct_test = {Path(row["path"]).stem for row in plan["items"] if row["split"] == "test"}
    reserved = set(grounding) | direct_test
    cache = root / "features"
    fingerprint = {"sample_ms": args.sample_ms, "delegate": args.vision_delegate, "model_sha256": None}
    with args.model.open("rb") as model:
        fingerprint["model_sha256"] = file_digest(model, "sha256").hexdigest()
    settings = root / "encoding.json"
    if settings.exists() and json.loads(settings.read_text()) != fingerprint:
        raise ValueError("运行目录的抽帧、后端或模型已改变，请使用另一目录做对照")
    save_json(settings, fingerprint)

    db = sqlite3.connect(root / "index.sqlite3")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS videos (id TEXT PRIMARY KEY, asset TEXT NOT NULL, split TEXT NOT NULL,
            category TEXT NOT NULL, queries TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS completed_assets (path TEXT PRIMARY KEY);
    """)
    remaining = args.max_videos
    with db:
        finished = {row[0] for row in db.execute("SELECT path FROM completed_assets")}
        recorded = {row[0]: row[1:] for row in db.execute("SELECT id, asset, split FROM videos")}
        eligible = [row for row in plan["items"] if row["split"] in args.splits
                    and row["category"] in args.categories and row["path"] not in finished]
        for asset in sorted(eligible, key=lambda row: (row["split"] != "train", row["bytes"])):
            split = asset["split"]
            target = root / "archives" / asset["path"]
            partial = target.with_suffix(target.suffix + ".part")
            missing = max(0, asset["bytes"] - (partial.stat().st_size if partial.exists() else 0))
            if not target.exists() and shutil.disk_usage(root).free < missing + 3 * GIB:
                raise ValueError(f"空间不足，无法下载 {asset['path']} 并保留工作空间")
            if split == "test" and Path(asset["path"]).stem not in grounding:
                with db:
                    db.execute("INSERT INTO completed_assets VALUES (?)", (asset["path"],))
                continue
            download(asset["path"], target)
            verified(asset, target)
            if split == "test":
                members = [(target.stem, target)]
                archive = None
            else:
                archive = ZipFile(target)
                members = [(Path(entry.filename).stem, entry) for entry in archive.infolist()
                           if entry.filename.lower().endswith(".mp4")]
            try:
                jobs = []
                for ident, member in members:
                    if split != "test" and ident in direct_test:
                        continue
                    video_split = "test" if ident in reserved else split
                    labels = grounding if video_split == "test" else annotations
                    if ident not in labels:
                        continue
                    if ident in recorded:
                        if recorded[ident] != (asset["path"], video_split):
                            raise ValueError(f"同一原片出现在两个官方分包：{ident}")
                        continue
                    jobs.append((ident, member, video_split))
                if len({ident for ident, _, _ in jobs}) != len(jobs):
                    raise ValueError(f"分包内出现重复视频 ID：{asset['path']}")
                if split != "test" and not members:
                    raise ValueError(f"分包中没有 MP4：{asset['path']}")
                consumed = 0
                while consumed < len(jobs) and remaining != 0:
                    count = min(args.batch_size, len(jobs) - consumed)
                    if remaining is not None:
                        count = min(count, remaining)
                    batch = jobs[consumed:consumed + count]
                    while archive and sum(entry.file_size for _, entry, _ in batch) > GIB and len(batch) > 1:
                        batch = batch[:len(batch) // 2]
                    with TemporaryDirectory(dir=root, prefix="encode-") as temporary:
                        workspace = Path(temporary)
                        (workspace / "videos").mkdir()
                        rows = []
                        for ident, member, video_split in batch:
                            media = workspace / "videos" / f"{ident}.mp4"
                            if archive:
                                extract_video(archive, member, media)
                            else:
                                media.hardlink_to(member)
                            labels = grounding if video_split == "test" else annotations
                            queries = manifest_rows(media, workspace, labels[ident], asset["category"], video_split,
                                                    None, random.Random(ident), official=video_split == "test",
                                                    minimum_ms=250, duration_limits=None)
                            source_id = sha256(media.relative_to(workspace).as_posix().encode()).hexdigest()[:24]
                            rows.append((ident, video_split, [{**query, "source": source_id} for query in queries]))
                        for cache_split in sorted({item[1] for item in rows}):
                            records = [query for _, item_split, group in rows if item_split == cache_split for query in group]
                            if records:
                                manifest = workspace / f"{cache_split}.json"
                                manifest.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
                                extract(None, args.model, cache / cache_split, False, manifest, args.workers,
                                        args.vision_delegate, args.sample_ms)
                        with db:
                            db.executemany("INSERT INTO videos VALUES (?, ?, ?, ?, ?)",
                                           [(ident, asset["path"], video_split, asset["category"],
                                             json.dumps(group, ensure_ascii=False)) for ident, video_split, group in rows])
                        recorded.update({ident: (asset["path"], video_split) for ident, video_split, _ in rows})
                    consumed += len(batch)
                    if remaining is not None:
                        remaining -= len(batch)
                    print(f"{asset['path']} · 本轮已处理 {consumed}/{len(jobs)} 条 · 累计 {len(recorded)} 条", flush=True)
            finally:
                if archive:
                    archive.close()
            if consumed == len(jobs):
                with db:
                    db.execute("INSERT INTO completed_assets VALUES (?)", (asset["path"],))
                if not args.keep_archives:
                    target.unlink()
            if remaining == 0:
                break
    counts = {split: {"videos": 0, "queries": 0, "without_valid_annotations": 0} for split in ("train", "dev", "test")}
    for split, queries in db.execute("SELECT split, queries FROM videos"):
        size = len(json.loads(queries))
        counts[split]["videos"] += bool(size)
        counts[split]["queries"] += size
        counts[split]["without_valid_annotations"] += not size
    save_json(root / "encoding-report.json", {"counts": counts,
              "assets": [row[0] for row in db.execute("SELECT path FROM completed_assets ORDER BY path")]})
    print(json.dumps(counts, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-output", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--sample-ms", type=int, default=2000)
    parser.add_argument("--vision-delegate", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--max-videos", type=int, help="限制本次新编码的原片，用于吞吐试跑")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=("train", "dev", "test"))
    args = parser.parse_args()
    if not args.root and not args.inventory_output:
        parser.error("指定 --root 编码，或仅用 --inventory-output 获取分包目录")
    if min(args.workers, args.batch_size) < 1 or args.sample_ms < 50 or (args.max_videos is not None and args.max_videos < 1):
        parser.error("批大小、进程数和试跑视频数必须为正，抽帧间隔至少 50 毫秒")
    if args.root:
        args.root.mkdir(parents=True, exist_ok=True)
        plan_path = args.root / "inventory.json"
        plan = json.loads(plan_path.read_text()) if plan_path.exists() else inventory()
        if not plan_path.exists():
            save_json(plan_path, plan)
        process(args.root, plan, args)
    else:
        plan = inventory()
    if args.inventory_output:
        save_json(args.inventory_output, plan)


if __name__ == "__main__":
    main()
