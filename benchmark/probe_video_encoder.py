"""Compare video and single-image encoders on identical fixed short windows."""

import argparse
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from benchmark.temporal_features import load_manifest, normalize_query, query_cache_key
from benchmark.youku_corpus import save_json
from sceneseek.search import temporal_iou
from sceneseek.video import sample_video


def windows(duration):
    width, stride = 8000, 4000
    last = max(0, duration - width)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return [(a, min(duration, a + width)) for a in starts]


def nearest(times, requested):
    right = np.searchsorted(times, requested).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(times[left] - requested) <= np.abs(times[right] - requested), left, right)


def compare(row, proposals, scores):
    top = np.argsort(-scores, kind="stable")[:5]
    expected = row["expected_ms"]
    recalled = [any(temporal_iou(a,b,*proposals[i]) >= .3 for i in top) for a,b in expected]
    reachable = sum(any(temporal_iou(a, b, *span) >= .3 for span in proposals) for a, b in expected)
    return {"id":row["id"],"expected_events":len(expected),"reachable_intervals":reachable,
            "recalled_top5":sum(recalled),
            "all_top5":bool(recalled) and all(recalled),"peak":float(scores.max()),
            "top5":[{"window":proposals[i],"score":float(scores[i])} for i in top]}


def summarize(rows):
    positive=[r for r in rows if r["expected_events"]]
    negative=[r for r in rows if not r["expected_events"]]
    auc=(sum((1 if a["peak"] > b["peak"] else .5 if a["peak"] == b["peak"] else 0)
             for a in positive for b in negative)/(len(positive)*len(negative))) if positive and negative else None
    return {"intervals":sum(r["expected_events"] for r in positive),
            "reachable_intervals":sum(r["reachable_intervals"] for r in positive),
            "events_in_top5":sum(r["recalled_top5"] for r in positive),
            "all_events_in_top5":sum(r["all_top5"] for r in positive),
            "positives":len(positive),"negatives":len(negative),"existence_peak_auc":auc}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--baseline-cache",type=Path,required=True)
    parser.add_argument("--official-repo",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeat-center-frame",action="store_true")
    args=parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA device is required for this bounded video encoder probe")
    sys.path.insert(0,str(args.official_repo.resolve()))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    start=perf_counter()
    encoder=Qwen3VLEmbedder(str(args.model.resolve()), max_frames=8, max_length=2048,
                           total_pixels=8*224*224, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    sources, rows=load_manifest(args.manifest)
    result={"embeddinggemma":[],"qwen3_vl_embedding_2b":[]}
    for row in rows:
        media = Path(sources[row["source"]]["path"])
        image_samples, duration=sample_video(media,1000,label_frames=False)
        proposals=windows(duration)
        positions=np.asarray([np.linspace(a,b,num=8,endpoint=False)+((b-a)/16) for a,b in proposals])
        selected=nearest(np.asarray([sample.time_ms for sample in image_samples]),positions)
        query_key=query_cache_key(row["query"])
        with np.load(args.baseline_cache/f"video-{row['source']}.npz",allow_pickle=False) as cache, \
             np.load(args.baseline_cache/f"query-{query_key}.npz",allow_pickle=False) as query:
            with media.open("rb") as stream:
                if str(cache["signature"]).rsplit(":", 1)[-1] != file_digest(stream, "sha256").hexdigest():
                    raise ValueError(f"Video bytes differ from the baseline cache: {row['id']}")
            similarity=cache["frames"] @ query["embedding"]
            if not np.array_equal(cache["ms"],[sample.time_ms for sample in image_samples]):
                raise ValueError("Image-baseline frames do not match the video probe")
            baseline=similarity[selected].mean(axis=1)
        query=encoder.process([{"text":normalize_query(row["query"]),
                               "instruction":"Retrieve short video clips that match the user's description."}])[0].float()
        docs=[]
        for indices in selected:
            images=[]
            if args.repeat_center_frame:
                indices = np.full_like(indices, indices[len(indices)//2])
            for index in indices:
                with Image.open(BytesIO(image_samples[index].jpeg)) as image:
                    thumb=image.convert("RGB")
                    thumb.thumbnail((224,224))
                    images.append(thumb)
            docs.append({"video":images})
        scores=[]
        for offset in range(0,len(docs),4):
            encoded=encoder.process(docs[offset:offset+4]).float()
            scores.extend((encoded @ query).cpu().tolist())
        if len(scores) != len(docs):
            raise ValueError(f"Unexpected document count for {row['id']}")
        for key, values in (("embeddinggemma",baseline),("qwen3_vl_embedding_2b",np.asarray(scores))):
            if not np.isfinite(values).all() or np.ptp(values)<=1e-6:
                raise ValueError(f"Invalid or constant scores in {key}: {row['id']}")
            result[key].append(compare(row,proposals,values))
        save_json(args.output.with_name(args.output.stem + "-partial.json"),
                  {"per_query": result, "completed": len(result["embeddinggemma"])})
        print(f"{row['id']} processed in {len(docs)} fixed windows",flush=True)
    report={"video_input":"center frame repeated" if args.repeat_center_frame else "ordered frames",
            "elapsed_seconds":round(perf_counter()-start,1),"cuda_peak_gib":round(torch.cuda.max_memory_allocated()/2**30,2),
            "scope":"fixed windows, top-five retrieval and existence separation; this does not measure phone runtime",
            "summary":{key:summarize(v) for key,v in result.items()},"per_query":result}
    save_json(args.output,report)
    print(json.dumps(report["summary"],ensure_ascii=False))


if __name__=="__main__":
    main()
