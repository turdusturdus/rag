#!/usr/bin/env python3
import argparse
import json
import re
import os
from typing import Dict, Iterable, List

WS_RE = re.compile(r"\s+")

def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def normalize_ws(s: str) -> str:
    return WS_RE.sub(" ", s).strip()

def split_w(text: str, words_per_chunk: int) -> List[str]:
    toks = text.split()
    out = []
    for i in range(0, len(toks), words_per_chunk):
        part = toks[i:i+words_per_chunk]
        if part:
            out.append(" ".join(part))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="wiki_pages.jsonl")
    ap.add_argument("--output", required=True, help="psgs_w100.jsonl")
    ap.add_argument("--words", type=int, default=100)
    ap.add_argument("--min_words", type=int, default=20)
    ap.add_argument("--drop_title_line", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    try:
        import orjson
        def dumps(o: Dict) -> str:
            return orjson.dumps(o).decode("utf-8")
    except Exception:
        def dumps(o: Dict) -> str:
            return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

    pages = 0
    passages = 0
    with open(args.output, "w", encoding="utf-8", buffering=8*1024*1024) as out:
        for page in iter_jsonl(args.input):
            pages += 1
            wid = str(page.get("wikipedia_id", "")).strip()
            title = str(page.get("wikipedia_title", "")).strip()
            raw_text = page.get("text") or ""
            if not isinstance(raw_text, str):
                raw_text = str(raw_text)

            # optional: drop leading "<title>\n"
            if args.drop_title_line:
                t = raw_text.lstrip()
                if title and t.startswith(title + "\n"):
                    raw_text = t[len(title)+1:]

            norm = normalize_ws(raw_text)
            if not norm:
                continue

            chunks = split_w(norm, args.words)
            for cid, chunk in enumerate(chunks):
                if len(chunk.split()) < args.min_words:
                    continue
                pid = f"{wid}_{cid:04d}" if wid else f"{pages}_{cid:04d}"
                rec = {
                    "id": pid,
                    "wikipedia_id": wid,
                    "chunk_id": cid,
                    "title": title,
                    "text": chunk,
                    "contents": f"{title}\n{chunk}" if title else chunk,
                }
                out.write(dumps(rec) + "\n")
                passages += 1

    print(f"[ok] pages={pages} passages={passages} -> {args.output}")

if __name__ == "__main__":
    main()
