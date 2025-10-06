# scripts/prep_qg_fr_plus.py  — robuste aux splits (PIAF/FQuAD)
import argparse, json, random, re, unicodedata, warnings
from pathlib import Path
from typing import Iterable, Tuple, Dict, Any, List

from datasets import load_dataset

APOS = {"’": "'", "ʼ": "'", "ꞌ": "'", "‘": "'", "´": "'", "`": "'"}

def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    for k, v in APOS.items():
        s = s.replace(k, v)
    s = re.sub(r"[ \u00A0]+", " ", s)
    return s.strip()

def first_answer(answers: Dict[str, Any]) -> Tuple[str, int]:
    if answers is None:
        return "", -1
    if "answers" in answers:
        answers = answers["answers"]
    txt = answers.get("text", [])
    pos = answers.get("answer_start", [])
    if isinstance(txt, str):
        txt = [txt]
    if isinstance(pos, int):
        pos = [pos]
    if txt and isinstance(txt[0], dict):
        txt = [t.get("text", "") for t in txt]
    if not txt:
        return "", -1
    a = str(txt[0] or "").strip()
    p = int(pos[0]) if pos else -1
    return a, p

def good_example(ctx: str, q: str, a: str) -> bool:
    if not (ctx and q and a):
        return False
    if len(a) < 2 or len(a) > 70:
        return False
    return a.lower() in ctx.lower()

def build_src(ctx: str, a: str) -> str:
    # même format que l'inférence (T5-style)
    return f"qg: type=generic answer={a} context: {ctx}\nquestion:"

def write_jsonl(path: Path, rows: List[Dict[str, str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

# ----------------------------- PIAF -----------------------------
def piaf_available_splits() -> List[str]:
    # essaie dynamiquement train/validation/test
    available = []
    for sp in ("train", "validation", "test"):
        try:
            load_dataset("etalab-ia/piaf", split=sp)
            available.append(sp)
        except Exception:
            pass
    return available or ["train"]  # par défaut

def yield_piaf_all() -> Iterable[Tuple[str, str, str]]:
    splits = piaf_available_splits()
    print(f"[PIAF] Splits disponibles: {splits}")
    for sp in splits:
        ds = load_dataset("etalab-ia/piaf", split=sp)
        for r in ds:
            ctx = norm(r.get("context", ""))
            q = norm(r.get("question", ""))
            answers = r.get("answers", r)
            a, _ = first_answer(answers)
            a = norm(a)
            yield ctx, q, a

# ----------------------------- FQuAD -----------------------------
def try_yield_fquad_online(split: str) -> Iterable[Tuple[str, str, str]]:
    # Peut échouer (téléchargement manuel requis)
    ds = load_dataset("illuin/fquad", split=split, trust_remote_code=True)
    for r in ds:
        ctx = norm(r["context"])
        q = norm(r["question"])
        a, _ = first_answer(r["answers"])
        a = norm(a)
        yield ctx, q, a

def try_yield_fquad_manual(split: str, data_dir: str) -> Iterable[Tuple[str, str, str]]:
    # Le builder 'fquad' local expose 'train' et 'validation'
    target_split = "train" if split == "train" else "validation"
    ds = load_dataset("fquad", data_dir=data_dir, split=target_split)
    for r in ds:
        ctx = norm(r["context"])
        q = norm(r["question"])
        a, _ = first_answer(r["answers"])
        a = norm(a)
        yield ctx, q, a

# ----------------------------- MAIN -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--limit-train", type=int, default=0)  # 0 = tout
    ap.add_argument("--limit-valid", type=int, default=0)
    ap.add_argument("--limit-test",  type=int, default=0)
    ap.add_argument("--fquad-dir", type=str, default="", help="Dossier avec train.json et valid.json (FQuAD local)")
    ap.add_argument("--skip-fquad", action="store_true", help="Ignorer FQuAD et n'utiliser que PIAF")
    args = ap.parse_args()

    pool: List[Tuple[str, str, str]] = []

    # === FQuAD (optionnel) ===
    if not args.skip_fquad:
        try:
            if args.fquad_dir:
                print(f"[FQuAD] Chargement local depuis: {args.fquad_dir}")
                for sp in ("train", "validation"):
                    for ctx, q, a in try_yield_fquad_manual(sp, args.fquad_dir):
                        pool.append((ctx, q, a))
            else:
                print("[FQuAD] Tentative via HuggingFace…")
                for sp in ("train", "validation"):
                    for ctx, q, a in try_yield_fquad_online(sp):
                        pool.append((ctx, q, a))
        except Exception as e:
            warnings.warn(
                f"[FQuAD] Impossible de charger FQuAD ({type(e).__name__}: {e}). "
                "→ On continue sans FQuAD. Télécharge et passe --fquad-dir <path> pour l'inclure."
            )

    # === PIAF (toujours) ===
    print("[PIAF] Chargement…")
    for ctx, q, a in yield_piaf_all():
        pool.append((ctx, q, a))

    # Filtrage + normalisation
    kept = []
    for ctx, q, a in pool:
        if good_example(ctx, q, a):
            kept.append({
                "src": build_src(ctx, a),
                "tgt": q,
                "answer": a,
                "context": ctx
            })

    # Déduplication
    seen = set()
    dedup = []
    for r in kept:
        key = (r["src"], r["tgt"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(r)

    random.seed(42)
    random.shuffle(dedup)

    # Split 80/10/10 (même si un seul split à l’origine)
    n = len(dedup)
    n_train = int(0.8 * n)
    n_valid = int(0.1 * n)
    train = dedup[:n_train]
    valid = dedup[n_train:n_train + n_valid]
    test  = dedup[n_train + n_valid:]

    if args.limit_train: train = train[:args.limit_train]
    if args.limit_valid: valid = valid[:args.limit_valid]
    if args.limit_test:  test  = test[:args.limit_test]

    out = Path(args.out_dir)
    write_jsonl(out / "qg_train.jsonl", train)
    write_jsonl(out / "qg_valid.jsonl", valid)
    write_jsonl(out / "qg_test.jsonl", test)

    print(f"Fusion OK: total={n} | train={len(train)} valid={len(valid)} test={len(test)}")
    print(f"→ {out/'qg_train.jsonl'}")

if __name__ == "__main__":
    main()
