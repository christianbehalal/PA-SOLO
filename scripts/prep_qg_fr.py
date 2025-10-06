# scripts/prep_qg_fr.py
import argparse, os, json, random, unicodedata
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["auto","fquad","piaf"], default="auto")
ap.add_argument("--limit-train", type=int, default=80000)
ap.add_argument("--limit-valid", type=int, default=5000)
ap.add_argument("--limit-test",  type=int, default=5000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

random.seed(args.seed)
os.makedirs("data", exist_ok=True)

def norm(s):
    if s is None: return ""
    s = unicodedata.normalize("NFKC", s).replace("\r"," ").replace("\n"," ")
    return " ".join(s.split()).strip()

def try_load_fquad():
    for name in ["fquad", "illuin/fquad"]:
        try:
            return load_dataset(name)
        except Exception:
            continue
    raise RuntimeError("Impossible de charger FQuAD (essaie --source piaf).")

def try_load_piaf():
    for name in ["piaf", "etalab-ia/piaf"]:
        try:
            return load_dataset(name)
        except Exception:
            continue
    raise RuntimeError("Impossible de charger PIAF.")

def choose_dataset():
    if args.source == "fquad": return try_load_fquad()
    if args.source == "piaf":  return try_load_piaf()
    try:
        return try_load_fquad()
    except Exception:
        return try_load_piaf()

print("Chargement du dataset QG (FR)…")
ds = choose_dataset()

def examples(split):
    out = []
    for ex in split:
        ctx = norm(ex.get("context") or ex.get("paragraphs") or "")
        q   = norm(ex.get("question") or "")
        ans = ex.get("answers") or ex.get("answer")
        if isinstance(ans, dict) and "text" in ans:
            avals = ans["text"]
            if isinstance(avals, list) and len(avals) > 0: a = norm(avals[0])
            else: a = norm(str(avals))
        elif isinstance(ans, list) and ans:
            a = norm(str(ans[0]))
        else:
            a = norm(str(ans or ""))
        if len(ctx) < 120 or len(q) < 6 or len(a) < 1:
            continue
        if a.lower() in {"oui","non"}:
            continue
        out.append({"context": ctx, "answer": a, "question": q})
    return out

splits = {}
if "train" in ds and "validation" in ds:
    splits["train"] = examples(ds["train"])
    splits["valid"] = examples(ds["validation"])
    pool = splits["valid"][:]
    random.shuffle(pool)
    splits["test"]  = pool[:max(1000, args.limit_test)]
else:
    all_ex = []
    for sp in ds:
        all_ex += examples(ds[sp])
    random.shuffle(all_ex)
    n = len(all_ex); n_tr = int(0.9*n); n_v = int(0.05*n)
    splits["train"] = all_ex[:n_tr]
    splits["valid"] = all_ex[n_tr:n_tr+n_v]
    splits["test"]  = all_ex[n_tr+n_v:]

def write_jsonl(rows, path, limit=None):
    seen = set(); buf = []
    for r in rows:
        key = (r["context"][:256], r["answer"].lower(), r["question"].lower())
        if key in seen:
            continue
        seen.add(key)
        buf.append(r)
        if limit and len(buf) >= limit:
            break
    with open(path, "w", encoding="utf-8") as f:
        for r in buf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(buf)} -> {path}")

write_jsonl(splits["train"], "data/qg_train.jsonl", args.limit_train or None)
write_jsonl(splits["valid"], "data/qg_valid.jsonl", args.limit_valid or None)
write_jsonl(splits["test"],  "data/qg_test.jsonl",  args.limit_test  or None)
