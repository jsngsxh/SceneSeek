"""Evaluate a multilingual image encoder on frozen search windows and hard contrasts."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from benchmark.probe_video_encoder import compare, nearest, summarize, windows
from benchmark.temporal_features import file_sha, load_manifest, normalize_query, query_cache_key
from benchmark.youku_corpus import save_json
from sceneseek.video import sample_video


def images_from_bytes(items):
    for item in items:
        with Image.open(BytesIO(item)) as image:
            yield image.convert("RGB")


def content_vectors(model, processor, images, device):
    import torch

    embeddings = []
    for start in range(0, len(images), 48):
        inputs = processor(images=images[start:start + 48], return_tensors="pt")
        pixels = {key: value.to(device) for key,value in inputs.items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            rows = model.get_image_features(**pixels)
        if not isinstance(rows, torch.Tensor):
            rows = rows.pooler_output
        embeddings.append(torch.nn.functional.normalize(rows.float(), dim=-1))
    return torch.cat(embeddings)


def text_vector(model, processor, query, device):
    import torch

    inputs = processor(text=[normalize_query(query)], padding="max_length", truncation=True, return_tensors="pt")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        row = model.get_text_features(**{k:v.to(device) for k,v in inputs.items()})
    if not isinstance(row, torch.Tensor):
        row = row.pooler_output
    return torch.nn.functional.normalize(row.float(), dim=-1)[0]


def fixed_window_comparison(args, model, processor, device):
    sources, rows = load_manifest(args.manifest)
    score = []
    for row in rows:
        media = Path(sources[row["source"]]["path"])
        samples, duration = sample_video(media, 1000, label_frames=False)
        times = np.asarray([sample.time_ms for sample in samples])
        with np.load(args.baseline_cache / f"video-{row['source']}.npz", allow_pickle=False) as previous:
            if (not np.array_equal(previous["ms"],times)
                    or str(previous["signature"]).rsplit(":",1)[-1] != file_sha(media)):
                raise ValueError(f"Video does not match frozen evaluator: {row['id']}")
        proposals = windows(duration)
        wanted = np.asarray([np.linspace(a,b,num=8,endpoint=False)+(b-a)/16 for a,b in proposals])
        picked = nearest(times,wanted)
        image_embeddings = content_vectors(model,processor,list(images_from_bytes(s.jpeg for s in samples)),device)
        query = text_vector(model,processor,row["query"],device)
        similarities = (image_embeddings @ query).cpu().numpy()[picked].mean(axis=1)
        if not np.isfinite(similarities).all() or np.ptp(similarities) <= 1e-6:
            raise ValueError(f"Invalid or constant scores for {row['id']}")
        score.append(compare(row,proposals,similarities))
        print(f"Public: {len(score)}/{len(rows)}",flush=True)
    return score


def hard_contrasts(path, model, processor, device):
    rows = []
    with ZipFile(path) as bundle:
        for item in json.loads(bundle.read("index.json")):
            images = list(images_from_bytes(bundle.read(name) for name in item["frames"]))
            visual = content_vectors(model,processor,images,device)
            query = text_vector(model,processor,item["query"],device)
            values = (visual @ query).cpu().numpy()
            for pair in item["comparisons"]:
                a = values[pair["positive_frames"]].mean()
                b = values[pair["negative_frames"]].mean()
                rows.append({"case":item["id"],"baseline_win":pair["old_mean_margin"]>0,
                             "siglip_win":bool(a > b),"old_mean_margin":pair["old_mean_margin"],
                             "siglip_margin":float(a-b)})
    return {"pairs":len(rows),"distinct_requests":len({r["case"] for r in rows}),
            "baseline_wins":sum(r["baseline_win"] for r in rows),
            "siglip_wins":sum(r["siglip_win"] for r in rows),"rows":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--baseline-cache",type=Path,required=True)
    parser.add_argument("--recorded-comparison",type=Path,required=True)
    parser.add_argument("--center-comparison",type=Path,required=True)
    parser.add_argument("--contrasts",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    import torch
    from transformers import AutoModel, AutoProcessor
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device=torch.device("cuda")
    start=perf_counter()
    model=AutoModel.from_pretrained(str(args.model),local_files_only=True).eval().to(device)
    processor=AutoProcessor.from_pretrained(str(args.model),local_files_only=True)
    old=json.loads(args.recorded_comparison.read_text())
    center=json.loads(args.center_comparison.read_text())
    siglip=fixed_window_comparison(args,model,processor,device)
    if [item["id"] for item in siglip] != [item["id"] for item in old["per_query"]["embeddinggemma"]]:
        raise ValueError("Changed public comparison set")
    summary={**old["summary"],"qwen3_vl_center":center["summary"]["qwen3_vl_embedding_2b"],
             "siglip2_base":summarize(siglip)}
    contrasts=hard_contrasts(args.contrasts,model,processor,device)
    report={"summary":summary,"known_hard_contrasts":contrasts,
            "per_query":{**old["per_query"],"qwen3_vl_center":center["per_query"]["qwen3_vl_embedding_2b"],"siglip2_base":siglip},
            "scope":"Matched windows and 5-candidate ranking; hard contrasts are a separate known local diagnostic.",
            "gpu_seconds":round(perf_counter()-start,1),"cuda_peak_gib":round(torch.cuda.max_memory_allocated()/2**30,2)}
    save_json(args.output,report)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    print(json.dumps({k:v for k,v in contrasts.items() if k!="rows"},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
