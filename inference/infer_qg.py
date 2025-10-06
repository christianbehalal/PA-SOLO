# inference/infer_qg.py
# mT5 question generation (beam search "classique", plusieurs retours)

import os
from typing import List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------- Lecture de fichiers texte / pdf / docx ----------

def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _read_pdf(path: str) -> str:
    import fitz  # pymupdf
    doc = fitz.open(path)
    pages = []
    for p in doc:
        pages.append(p.get_text())
    return "\n".join(pages)

def _read_docx(path: str) -> str:
    import docx
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)

def load_text_from_file(path: str) -> str:
    ext = os.path.splitext(path.lower())[1]
    if ext == ".txt":
        return _read_txt(path)
    if ext == ".pdf":
        return _read_pdf(path)
    if ext == ".docx":
        return _read_docx(path)
    raise RuntimeError(f"Format non supporté: {ext}")

# ---------- Modèle ----------

def build_qg(model_dir: str, device: Optional[str] = None):
    """
    Charge le modèle QG:
      - si `model_dir` est un dossier contenant les fichiers HF (config.json, tokenizer, model.safetensors),
        on l’utilise;
      - sinon, on fait un fallback sur 'google/mt5-small'.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    use_fallback = True
    if os.path.isdir(model_dir):
        has_cfg = os.path.exists(os.path.join(model_dir, "config.json"))
        has_tok = os.path.exists(os.path.join(model_dir, "tokenizer.json")) or \
                  os.path.exists(os.path.join(model_dir, "spiece.model"))
        has_wts = any(os.path.exists(os.path.join(model_dir, f))
                      for f in ("model.safetensors", "pytorch_model.bin"))
        if has_cfg and has_tok and has_wts:
            use_fallback = False

    model_id = model_dir if not use_fallback else "google/mt5-small"
    if use_fallback:
        print(f"[WARN] QG: pas de dossier complet trouvé à '{model_dir}', fallback -> {model_id}")

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    model.to(device)
    model.eval()
    return tok, model, device

# ---------- Nettoyage ----------

def _clean(s: str) -> str:
    s = s.strip()
    # Retirer préfixes éventuels du style "question:" produits par certains checkpoints
    for pref in ("question:", "Question:", "questions:", "Questions:"):
        if s.lower().startswith(pref.lower()):
            s = s[len(pref):].strip()
    # Ajouter un "?" final si pertinent
    if len(s) > 0 and s[-1].isalpha() and "?" not in s[-3:]:
        s += " ?"
    return s

# ---------- Génération ----------

def generate_qg(
    text: str,
    n: int = 5,
    beams: int = 4,
    answers: Optional[List[str]] = None,  # ignoré ici: beam "classique" sans guidage
    tokenizer: Optional[AutoTokenizer] = None,
    model: Optional[AutoModelForSeq2SeqLM] = None,
    device: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """
    Renvoie une liste [(question, answer)].
    Ici on ne produit PAS les réponses (answer=""), car l'app n'affiche que les questions.

    Astuce clé: on fixe num_return_sequences=n et num_beams >= n
    pour obtenir n candidats via beam search en une seule passe.
    """
    assert tokenizer is not None and model is not None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Prompt simple type T5: "generate questions: <context>"
    prompt = f"generate question: {text}"

    enc = tokenizer(
        prompt,
        truncation=True,
        max_length=512,       # sûr pour CPU
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    num_beams = max(1, beams, n)            # IMPORTANT: beams >= n
    num_return_sequences = min(n, num_beams)  # HF exige <= num_beams si do_sample=False

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,                 # beam "classique"
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            early_stopping=True,
            max_new_tokens=64,
            min_new_tokens=8,
            no_repeat_ngram_size=3,
            length_penalty=1.2,
        )

    texts = tokenizer.batch_decode(out, skip_special_tokens=True)

    # Dédup + nettoyage
    seen = set()
    questions: List[str] = []
    for t in texts:
        t = _clean(t)
        if t and t not in seen:
            seen.add(t)
            questions.append(t)
        if len(questions) >= n:
            break

    # Si on en a moins que demandé (ça peut arriver), on complète en répétant le meilleur
    if len(questions) == 0:
        questions = ["Quelle est la question principale du texte ?"]
    while len(questions) < n:
        questions.append(questions[0])

    # On renvoie des tuples (question, "") pour compat avec l'app
    return [(q, "") for q in questions[:n]]
