"""Extract and cache frozen on-device model features for temporal training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import file_digest, sha256
import json
from multiprocessing import get_context
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import mediapipe as mp
import numpy as np

from sceneseek.video import sample_video

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / ".runtime/offline/model/embeddinggemma-2-text-vision-440m.litertlm"
FEATURE_DIR = ROOT / ".runtime/temporal/features"
INTERVAL_MS = 1000
VISION_TOKENS = 70


def normalize_query(query: str) -> str:
    # Match the Android query prefix and suffix normalization used with these weights.
    text = re.sub(r"^(?:请\s*)?(?:给我|帮我)?(?:找一下|找出来|找出|查找|寻找|搜索|找)\s*", "", query.strip())
    text = re.sub(r"[，,]\s*(?:每次|分别|都单独).*$", "", text)
    text = re.sub(r"[。！!？?]+$", "", text)
    return re.sub(r"(?:的)?(?:片段|镜头|过程)$", "", text).strip() or query


def load_cases() -> tuple[dict, list[dict], list[dict]]:
    directory = ROOT / "benchmark"
    config = json.loads((directory / "temporal_cases.json").read_text(encoding="utf-8"))
    sources = {item["id"]: item for item in config["sources"]}
    benchmark = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    full = [{**case, "source": Path(case["video"]).stem} for case in benchmark] + config["extra_cases"]
    quality = {case["id"]: case for case in json.loads((directory / "quality_cases.json").read_text(encoding="utf-8"))}
    audit = [{**quality[case["id"]], "source": case["source"]} for case in config["audit_cases"]]
    return sources, full, audit


def load_manifest(path: Path) -> tuple[dict, list[dict]]:
    path = path.resolve(strict=True)
    data = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()] if path.suffix == ".jsonl" else json.loads(data)
    sources, cases = {}, []
    seen = set()
    for row in rows:
        video = (path.parent / row["video"]).resolve(strict=True)
        if not video.is_file() or not video.is_relative_to(path.parent):
            raise ValueError(f"视频必须位于批次目录内：{row['video']}")
        source = sha256(str(video.relative_to(path.parent)).encode()).hexdigest()[:24]
        group = str(row.get("group_id") or source)
        if row["id"] in seen or not row["query"].strip():
            raise ValueError(f"查询为空或样本 ID 重复：{row['id']}")
        for field, ranges in (("expected_ms", row["expected_ms"]), ("background_ms", row.get("background_ms", []))):
            if any(type(start) is not int or type(end) is not int or not 0 <= start < end for start, end in ranges):
                raise ValueError(f"无效的毫秒区间：{row['id']} {field}")
        seen.add(row["id"])
        if source in sources and sources[source]["group"] != group:
            raise ValueError(f"同一文件必须放在同一个原片组：{row['video']}")
        sources[source] = {"path": str(video), "group": group}
        cases.append({**row, "source": source})
    if not cases:
        raise ValueError("批次没有样本")
    return sources, cases


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_cache(path: Path, signature: str, **arrays) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, signature=signature, **arrays)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def current(path: Path, signature: str) -> bool:
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as saved:
        return str(saved["signature"]) == signature


def query_cache_key(query: str) -> str:
    return sha256(query.encode("utf-8")).hexdigest()


def extract_group(sources: dict, cases: dict, media_dir: Path | None, model: Path, cache: Path,
                  model_sig: str, vision_delegate: str, sample_ms: int) -> None:
    with ExitStack() as resources:
        # LiteRT's compiled-weight cache is not safe to build from several processes at once.
        runtime_cache = resources.enter_context(TemporaryDirectory(dir=cache.resolve(), prefix="litert-"))
        options = mp.tasks.retrieval.UniversalEmbedderOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            l2_normalize=True, max_input_length=256, vision_tokens_per_image=VISION_TOKENS,
            cache_dir=runtime_cache,
            text_delegate=mp.tasks.BaseOptions.Delegate.CPU,
            vision_delegate=getattr(mp.tasks.BaseOptions.Delegate, vision_delegate.upper()),
        )
        embedder = resources.enter_context(mp.tasks.retrieval.UniversalEmbedder.create_from_options(options))
        for source_id, queries in cases.items():
            source = sources[source_id]
            if "path" in source:
                path = ROOT / source["path"]
            elif media_dir is not None:
                path = media_dir / source["local_file"]
            else:
                raise ValueError(f"本地原片 {source_id} 需要用 --media-dir 指定目录")
            path = path.resolve(strict=True)
            vision_sig = model_sig if vision_delegate == "cpu" else f"{model_sig}:vision-{vision_delegate}"
            sig = f"{vision_sig}:{sample_ms}:{file_sha(path)}"
            target = cache / f"video-{source_id}.npz"
            if not current(target, sig):
                started = perf_counter()
                samples, duration = sample_video(path, sample_ms, label_frames=False)
                vectors = []
                for sample in samples:
                    output = embedder.embed_image(sample.jpeg)
                    vectors.append(output.embeddings[0].embedding)
                    if len(vectors) % 25 == 0:
                        print(f"{source_id} · {len(vectors)}/{len(samples)} 帧", flush=True)
                write_cache(target, sig, ms=np.asarray([s.time_ms for s in samples], dtype=np.int64),
                            duration_ms=duration, frames=np.asarray(vectors, dtype=np.float32))
                print(f"{source_id} · encoded_frames={len(samples)} elapsed_seconds={perf_counter() - started:.3f}",
                      flush=True)
            print(f"{source_id} · 特征已就绪", flush=True)
            for case in queries:
                prompt = "task: search result | query: " + normalize_query(case["query"])
                key = query_cache_key(case["query"])
                query_target = cache / f"query-{key}.npz"
                query_sig = f"{model_sig}:{prompt}"
                if not current(query_target, query_sig):
                    output = embedder.embed_text(prompt)
                    write_cache(query_target, query_sig, embedding=np.asarray(
                        output.embeddings[0].embedding, dtype=np.float32))


def extract(media_dir: Path | None, model: Path, cache: Path, include_audit: bool,
            manifest: Path | None = None, workers: int = 1, vision_delegate: str = "cpu",
            sample_ms: int = INTERVAL_MS) -> None:
    if manifest is None:
        sources, full, audit = load_cases()
        selected = full + audit if include_audit else full
    else:
        sources, selected = load_manifest(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    model_sig = f"{file_sha(model)}:{mp.__version__}:{VISION_TOKENS}"
    by_source: dict[str, list[dict]] = {}
    for case in selected:
        by_source.setdefault(case["source"], []).append(case)
    if workers == 1:
        extract_group(sources, by_source, media_dir, model, cache, model_sig, vision_delegate, sample_ms)
        return
    chunks: list[dict[str, list[dict]]] = [{} for _ in range(min(workers, len(by_source)))]
    for index, (source, queries) in enumerate(by_source.items()):
        chunks[index % len(chunks)][source] = queries
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(extract_group, sources, chunk, media_dir, model, cache, model_sig, vision_delegate, sample_ms)
                for chunk in chunks]
        for job in jobs:
            job.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-dir", type=Path, help="附带原片的本地目录")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cache", type=Path, default=FEATURE_DIR)
    parser.add_argument("--include-audit", action="store_true", help="同时提取太阳和篮球的回归特征")
    parser.add_argument("--manifest", type=Path, help="批次 JSON 或 JSONL")
    parser.add_argument("--workers", type=int, default=1, help="按原片并行提取的进程数")
    parser.add_argument("--vision-delegate", choices=("cpu", "gpu"), default="cpu", help="LiteRT 图像编码后端")
    parser.add_argument("--sample-ms", type=int, default=INTERVAL_MS, help="抽帧间隔，精细复核可用 250 毫秒")
    args = parser.parse_args()
    if args.workers < 1 or args.sample_ms < 50 or (args.manifest and args.include_audit):
        parser.error("进程数至少为 1，间隔至少 50 毫秒，外部批次与内置抽检应分别运行")
    extract(args.media_dir, args.model, args.cache, args.include_audit, args.manifest, args.workers,
            args.vision_delegate, args.sample_ms)


if __name__ == "__main__":
    main()
