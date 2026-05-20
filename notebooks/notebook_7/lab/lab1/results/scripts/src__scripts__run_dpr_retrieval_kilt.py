#!/usr/bin/env python3
import argparse
import json
from typing import List

from pyserini.search.faiss import FaissSearcher
from pyserini.encode import DprQueryEncoder


def wid_from_docid(docid: str) -> str:
    if "_" in docid:
        return docid.split("_", 1)[0]
    return docid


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
    # szybkie liczenie linii bez trzymania pliku w RAM
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="KILT task jsonl, np. data/tasks/nq-dev-kilt.jsonl")
    ap.add_argument("--faiss", required=True, help="FAISS index dir, np. indexes/faiss.mini-dpr-psgs_w100")
    ap.add_argument("--out", required=True, help="output predictions jsonl")
    ap.add_argument("--k_pages", type=int, default=100)
    ap.add_argument("--k_passages", type=int, default=1000)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--no_count", action="store_true", help="nie licz linii na starcie (szybszy start, brak %)")
    ap.add_argument("--flush_every", type=int, default=200, help="co ile przykładów flushować plik")
    args = ap.parse_args()

    # tqdm optional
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

    q_encoder = DprQueryEncoder("facebook/dpr-question_encoder-single-nq-base", device=args.device)
    searcher = FaissSearcher(args.faiss, q_encoder)

    pbar = None
    if tqdm is not None:
        pbar = tqdm(total=total, desc="DPR retrieval", unit="q")

    n = 0
    with open(args.task, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            ex = json.loads(line)
            q = ex.get("input", "")

            hits = searcher.search(q, k=args.k_passages)

            wids = unique_in_order([wid_from_docid(h.docid) for h in hits])[: args.k_pages]

            pred = {
                "id": ex.get("id"),
                "input": q,
                "output": [
                    {
                        "answer": "",
                        "provenance": [{"wikipedia_id": wid} for wid in wids],
                    }
                ],
            }
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")

            n += 1
            if pbar:
                pbar.update(1)
                if n % 50 == 0:
                    # pokazuj tempo na pasku
                    pbar.set_postfix(k_pages=args.k_pages, k_passages=args.k_passages)

            if n % args.flush_every == 0:
                fout.flush()

    if pbar:
        pbar.close()


if __name__ == "__main__":
    main()
