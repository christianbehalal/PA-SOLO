# scripts/prep_mlsum_fr.py
import argparse, json, os, unicodedata, random
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--limit-train", type=int, default=0)   # 100k
ap.add_argument("--limit-valid", type=int, default=0)    # 10k
ap.add_argument("--limit-test",  type=int, default=0)    # 10k
ap.add_argument("--min-src-ch", type=int, default=400)       # sources trop courtes -> peu informatives
ap.add_argument("--max-src-ch", type=int, default=6000)
ap.add_argument("--min-tgt-ch", type=int, default=80)
ap.add_argument("--max-tgt-ch", type=int, default=600)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

random.seed(args.seed)
os.makedirs("data", exist_ok=True)

def norm(s: str) -> str:
    if s is None: return ""
    s = s.replace("\r", " ").replace("\n", " ")
    s = " ".join(s.split())
    s = unicodedata.normalize("NFKC", s)
    return s.strip()

def keep(src, tgt):
    if not src or not tgt: return False
    ls, lt = len(src), len(tgt)
    if ls < args.min_src_ch or ls > args.max_src_ch: return False
    if lt < args.min_tgt_ch or lt > args.max_tgt_ch: return False
    # éviter targets quasi-identiques à la source
    if tgt in src or len(set(tgt.split())) < 6: return False
    return True

def write_jsonl(split, path, limit=None):
    seen = set()
    buf  = []
    for ex in split:
        src = norm(ex.get("text", ""))
        tgt = norm(ex.get("summary", ""))
        if not keep(src, tgt):
            continue
        # dédup par source
        key = src[:1024]
        if key in seen:
            continue
        seen.add(key)
        buf.append({"src": src, "tgt": tgt})
        if limit and len(buf) >= limit:
            break
    random.shuffle(buf)
    with open(path, "w", encoding="utf-8") as f:
        for r in buf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(buf)} -> {path}")

print("Downloading MLSUM (fr)...")
ds = load_dataset("reciTAL/mlsum", "fr")

write_jsonl(ds["train"],      "data/sum_train.jsonl", args.limit_train)
write_jsonl(ds["validation"], "data/sum_valid.jsonl", args.limit_valid)
write_jsonl(ds["test"],       "data/sum_test.jsonl",  args.limit_test)
