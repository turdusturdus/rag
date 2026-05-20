#!/usr/bin/env python3
import argparse
import json
from typing import List

from pyserini.search.lucene import LuceneSearcher


def wid_from_docid(docid: str) -> str:
    return docid.split("_", 1)[0] if "_" in docid else docid


def unique_in_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--lucene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_pages", type=int, default=100)
    ap.add_argument("--k_passages", type=int, default=1000)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--rm3", action="store_true")
    ap.add_argument("--fb_terms", type=int, default=10)
    ap.add_argument("--fb_docs", type=int, default=10)
    ap.add_argument("--orig_weight", type=float, default=0.5)
    ap.add_argument("--no_count", action="store_true")
    ap.add_argument("--flush_every", type=int, default=200)
    args = ap.parse_args()

    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    total = None
    if not args.no_count:
        try:
            total = count_lines(args.task)
        except Exception:
            total = None

    s = LuceneSearcher(args.lucene)
    s.set_bm25(k1=args.k1, b=args.b)
    if args.rm3:
        s.set_rm3(fb_terms=args.fb_terms, fb_docs=args.fb_docs, original_query_weight=args.orig_weight)

    pbar = tqdm(total=total, desc="BM25 retrieval", unit="q") if tqdm is not None else None

    n = 0
    with open(args.task, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            ex = json.loads(line)
            q = ex.get("input", "") or ""

            hits = s.search(q, k=args.k_passages)
            wids = unique_in_order([wid_from_docid(h.docid) for h in hits])[: args.k_pages]

            pred = {
                "id": ex.get("id"),
                "input": q,
                "output": [{"answer": "", "provenance": [{"wikipedia_id": wid} for wid in wids]}],
            }
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")

            n += 1
            if pbar:
                pbar.update(1)
                if n % 50 == 0:
                    pbar.set_postfix(k_pages=args.k_pages, k_passages=args.k_passages, k1=args.k1, b=args.b, rm3=args.rm3)

            if n % args.flush_every == 0:
                fout.flush()

    if pbar:
        pbar.close()


if __name__ == "__main__":
    main()
