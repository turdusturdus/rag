#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, List, Tuple, Optional, Dict, Any


def load_json_bytes(line_bytes: bytes) -> Dict[str, Any]:
    # orjson na bytes jest najszybsze i nie wymaga decode
    try:
        import orjson  # type: ignore
        return orjson.loads(line_bytes)
    except Exception:
        # fallback
        return json.loads(line_bytes.decode("utf-8", errors="replace"))


def count_lines_fast(path: str) -> int:
    # szybkie liczenie linii bez RAM
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def iter_jsonl_bytes(path: str) -> Iterable[Tuple[Dict[str, Any], int]]:
    """
    Streaming iterator po JSONL otwartym jako bytes.
    Yields: (obj, bytes_len_of_line_in_file)
    """
    with open(path, "rb") as f:
        for raw in f:
            if not raw.strip():
                yield {}, len(raw)
                continue
            yield load_json_bytes(raw), len(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="psgs_w100.jsonl (id,title,contents)")
    ap.add_argument("--out_dir", required=True, help="np. indexes/dpr/.../faiss.dpr_flatip")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | cuda:0")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--ctx_model", default="facebook/dpr-ctx_encoder-single-nq-base")

    # threads / progress
    ap.add_argument("--num_threads", type=int, default=4, help="torch CPU threads (set_num_threads)")
    ap.add_argument("--interop_threads", type=int, default=1, help="torch interop threads (set_num_interop_threads)")
    ap.add_argument("--no_count", action="store_true", help="nie licz linii na starcie (szybszy start)")
    ap.add_argument(
        "--progress_mode",
        choices=["auto", "lines", "bytes"],
        default="auto",
        help="auto: lines jeśli liczymy, inaczej bytes; bytes daje ETA bez liczenia linii",
    )
    ap.add_argument("--log_every", type=int, default=200, help="log co N batchy (stderr)")
    ap.add_argument("--max_length", type=int, default=256, help="max length dla DPR ctx encoder tokenizer")
    args = ap.parse_args()

    # ---- Force BLAS/OpenMP threads BEFORE importing torch/faiss ----
    if args.device.startswith("cpu"):
        # jeśli masz już ustawione w env, to defaultowo NIE nadpisujemy.
        # jeśli chcesz "na sztywno" wymusić, zamień setdefault -> os.environ["..."]=...
        os.environ.setdefault("OMP_NUM_THREADS", str(args.num_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(args.num_threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.num_threads))
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(args.num_threads))
        os.environ.setdefault("NUMEXPR_NUM_THREADS", str(args.num_threads))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index"
    docid_path = out_dir / "docid"
    meta_path = out_dir / "meta.json"

    import faiss  # type: ignore
    import torch  # type: ignore
    from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast  # type: ignore

    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        tqdm = None

    # ---- Torch threads ----
    if args.device.startswith("cpu"):
        try:
            torch.set_num_threads(max(1, int(args.num_threads)))
            torch.set_num_interop_threads(max(1, int(args.interop_threads)))
        except Exception:
            pass

    device = torch.device(args.device)

    tok = DPRContextEncoderTokenizerFast.from_pretrained(args.ctx_model)
    model = DPRContextEncoder.from_pretrained(args.ctx_model)
    model.to(device)
    model.eval()

    # ---- Decide progress total (lines or bytes) ----
    total_lines: Optional[int] = None
    total_bytes: Optional[int] = None

    corpus_size_bytes = None
    try:
        corpus_size_bytes = os.path.getsize(args.corpus)
    except Exception:
        corpus_size_bytes = None

    mode = args.progress_mode
    if mode == "auto":
        mode = "lines" if (not args.no_count) else "bytes"

    if mode == "lines":
        if not args.no_count and tqdm is not None:
            try:
                total_lines = count_lines_fast(args.corpus)
            except Exception:
                total_lines = None
        # jeśli nie udało się policzyć, spadnij do bytes (żeby ETA działało)
        if total_lines is None:
            mode = "bytes"

    if mode == "bytes":
        if corpus_size_bytes is not None:
            total_bytes = corpus_size_bytes

    # ---- Streaming FAISS build ----
    index = None
    dim = None
    n_vec = 0
    n_seen_valid = 0
    n_seen_lines = 0
    n_skipped = 0
    n_batches = 0
    bytes_read = 0

    buf: List[Tuple[str, str]] = []

    def flush(buf_local: List[Tuple[str, str]]) -> List[str]:
        nonlocal index, dim, n_vec, n_batches
        if not buf_local:
            return []

        docids = [d for d, _ in buf_local]
        texts = [t for _, t in buf_local]

        with torch.no_grad():
            batch = tok(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            emb = out.pooler_output.detach().cpu().numpy().astype("float32")

        if index is None:
            dim = int(emb.shape[1])
            index = faiss.IndexFlatIP(dim)

        index.add(emb)
        n_vec += int(emb.shape[0])
        n_batches += 1
        return docids

    # ---- Progress bar (ETA) ----
    pbar = None
    if tqdm is not None:
        if mode == "lines":
            pbar = tqdm(
                total=total_lines,
                desc="Encoding -> FAISS (lines)",
                unit="line",
                mininterval=0.5,
            )
        else:
            # bytes mode: ETA działa bez liczenia linii
            pbar = tqdm(
                total=total_bytes,
                desc="Encoding -> FAISS (bytes)",
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                mininterval=0.5,
            )

    t0 = time.time()
    last_log_t = t0

    with open(docid_path, "w", encoding="utf-8") as f_doc:
        for rec, blen in iter_jsonl_bytes(args.corpus):
            bytes_read += blen
            n_seen_lines += 1

            # update progress first (żeby ETA nie "stawało" na batch flush)
            if pbar:
                if mode == "lines":
                    pbar.update(1)
                else:
                    # bytes
                    pbar.update(blen)

            # skip empty lines
            if not rec:
                n_skipped += 1
                continue

            docid = rec.get("id")
            if not docid:
                n_skipped += 1
                continue

            title = rec.get("title") or ""
            contents = rec.get("contents") or ""
            text = f"{title} {contents}".strip()
            if not text:
                n_skipped += 1
                continue

            buf.append((str(docid), text))
            n_seen_valid += 1

            if len(buf) >= args.batch_size:
                written_docids = flush(buf)
                for d in written_docids:
                    f_doc.write(d + "\n")
                buf = []

            # stats on bar
            if pbar and n_seen_lines % (args.batch_size * 10) == 0:
                elapsed = time.time() - t0
                rate = (bytes_read / elapsed) if (elapsed > 0 and mode == "bytes") else (n_seen_lines / elapsed if elapsed > 0 else 0.0)
                if mode == "bytes":
                    pbar.set_postfix(vec=n_vec, skipped=n_skipped, bs=args.batch_size, speed=f"{rate/1024/1024:.2f} MiB/s")
                else:
                    pbar.set_postfix(vec=n_vec, skipped=n_skipped, bs=args.batch_size, speed=f"{rate:.1f} lines/s")

            # periodic log
            if args.log_every > 0 and n_batches > 0 and (n_batches % args.log_every == 0):
                now = time.time()
                if now - last_log_t > 0.5:
                    elapsed = now - t0
                    if mode == "bytes":
                        speed = (bytes_read / elapsed) if elapsed > 0 else 0.0
                        print(
                            f"[log] lines={n_seen_lines} valid={n_seen_valid} vec={n_vec} skipped={n_skipped} "
                            f"batches={n_batches} speed={speed/1024/1024:.2f} MiB/s",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        speed = (n_seen_lines / elapsed) if elapsed > 0 else 0.0
                        print(
                            f"[log] lines={n_seen_lines} valid={n_seen_valid} vec={n_vec} skipped={n_skipped} "
                            f"batches={n_batches} speed={speed:.1f} lines/s",
                            file=sys.stderr,
                            flush=True,
                        )
                    last_log_t = now

        # flush tail
        if buf:
            written_docids = flush(buf)
            for d in written_docids:
                f_doc.write(d + "\n")
            buf = []

    if pbar:
        pbar.close()

    if index is None:
        raise SystemExit("ERROR: index is empty (no valid records with id+contents/title).")

    faiss.write_index(index, str(index_path))

    elapsed = time.time() - t0
    meta = {
        "ctx_model": args.ctx_model,
        "device": args.device,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "progress_mode": mode,
        "index_type": "IndexFlatIP",
        "vectors": n_vec,
        "dim": dim,
        "seen_lines": n_seen_lines,
        "seen_valid": n_seen_valid,
        "skipped": n_skipped,
        "batches": n_batches,
        "elapsed_sec": elapsed,
        "avg_vectors_per_sec": (n_vec / elapsed) if elapsed > 0 else None,
        "avg_lines_per_sec": (n_seen_lines / elapsed) if elapsed > 0 else None,
        "avg_mib_per_sec": ((bytes_read / elapsed) / 1024 / 1024) if elapsed > 0 else None,
        "threads": {
            "num_threads_arg": args.num_threads,
            "interop_threads_arg": args.interop_threads,
            "torch_num_threads": None,
            "torch_interop_threads": None,
            "env": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
                "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            },
        },
        "files": {"index": str(index_path), "docid": str(docid_path)},
        "corpus": {
            "path": args.corpus,
            "size_bytes": corpus_size_bytes,
            "bytes_read": bytes_read,
        },
    }

    try:
        import torch  # type: ignore
        meta["threads"]["torch_num_threads"] = torch.get_num_threads()
        meta["threads"]["torch_interop_threads"] = torch.get_num_interop_threads()
    except Exception:
        pass

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("OK")
    print("index:", index_path, "vectors:", n_vec, "dim:", dim)
    print("meta :", meta_path)


if __name__ == "__main__":
    main()
