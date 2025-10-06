# infer_sum.py
import argparse, os, sys, json, re, unicodedata
import torch, sentencepiece as spm
from models.tiny_transformer import TinyTransformerSeq2Seq

# --------------------- utils texte ---------------------
_FR_STOPS = {
    "le","la","les","un","une","des","du","de","d","au","aux","et","ou","mais",
    "en","dans","sur","sous","avec","sans","pour","par","à","a","est","sont",
    "il","ils","elle","elles","on","nous","vous","ce","cet","cette","ces","qui",
    "que","quoi","dont","où","ne","pas","plus","moins","se","sa","son","ses",
    "leur","leurs","l","y","aujourd","hui"
}

def _split_sentences(text: str):
    text = re.sub(r"\s+", " ", (text or "").strip())
    sents = re.split(r"(?<=[\.\!\?…])\s+(?=[A-ZÉÈÀÂÊÎÔÛÇ0-9])", text)
    return [s.strip() for s in sents if s.strip()]

def _normalize_fr(s: str) -> str:
    if not s: return s
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    # corrections usuelles
    s = re.sub(r"\blors\s+(du\s+)?14\s+juillet\b", "lors du 14 juillet", s, flags=re.IGNORECASE)
    s = re.sub(r"\bRevue Nationale Stratégique\b", "Revue nationale stratégique", s)
    # ponctuation
    s = re.sub(r"\s+([;:\?!])", r"\1", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*\.\s*", ". ", s)
    return s.strip()

def _postprocess_summary(text: str, max_sents: int = 3) -> str:
    text = _normalize_fr(text)
    sents = _split_sentences(text)
    sents = [s[0].upper()+s[1:] if s else s for s in sents]
    return " ".join(sents[:max_sents]) or text

def _content_jaccard(a: str, b: str):
    tok = lambda t: {w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+", t or "") if w.lower() not in _FR_STOPS and len(w)>2}
    A, B = tok(a), tok(b)
    if not A or not B: return 0.0
    return len(A & B)/len(A | B)

def _extract_proper_keywords(source: str, max_len=4):
    """
    Capte des suites de mots capitalisés (ex. Hôtel de Brienne, Revue nationale stratégique).
    Heuristique simple pour le FR.
    """
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-’']+", unicodedata.normalize("NFKC", source or ""))
    joiners = {"de","des","du","la","le","les","et","d’","d'", "à", "aux", "au"}
    spans = []
    i = 0
    while i < len(words):
        w = words[i]
        if w and w[0].isupper():
            cur = [w]
            j = i + 1
            while j < len(words) and len(cur) < max_len:
                nxt = words[j]
                if nxt and (nxt[0].isupper() or nxt.lower() in joiners):
                    cur.append(nxt); j += 1
                else:
                    break
            if len(cur) >= 2:
                spans.append(" ".join(cur))
            i = j
        else:
            i += 1
    # nettoie / dédoublonne
    spans = sorted(set(" ".join(s.split()) for s in spans), key=len, reverse=True)
    return spans[:20]

# --- Fallback extractif très simple (3 phrases par défaut)
def _extractive_summary(text: str, k: int = 3) -> str:
    # Découpe en phrases
    sents = _split_sentences(text or "")
    if not sents:
        return (text or "").strip()

    # Fréquences de mots (sans stopwords), pour noter les phrases
    freq = {}
    for s in sents:
        for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+", s.lower()):
            if len(w) <= 2 or w in _FR_STOPS:
                continue
            freq[w] = freq.get(w, 0) + 1

    def score(sent: str) -> int:
        return sum(freq.get(w.lower(), 0) for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+", sent))

    ranked = sorted(((score(s), i, s) for i, s in enumerate(sents)),
                    key=lambda t: (-t[0], t[1]))
    top = sorted(ranked[:k], key=lambda t: t[1])
    return _normalize_fr(" ".join(s for _, _, s in top))


# --------------------- décodage ---------------------
def greedy_decode(model, src_ids, pad=0, bos=2, eos=3, max_new=180, min_new=40):
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = (src == pad)
    ys = torch.tensor([[bos]], dtype=torch.long, device=device)
    for t in range(max_new):
        tlen = ys.size(1)
        tgt_mask = torch.triu(torch.ones(tlen, tlen, device=device, dtype=torch.bool), diagonal=1)
        out = model.tf(
            model.pos_enc(model.src_emb(src) * (model.d_model ** 0.5)),
            model.pos_dec(model.tgt_emb(ys) * (model.d_model ** 0.5)),
            tgt_mask=tgt_mask, src_key_padding_mask=src_mask
        )
        logits = model.proj(out[:, -1, :])
        if t < min_new:
            logits[0, eos] = -1e9
        next_id = torch.argmax(logits, dim=-1, keepdim=True)
        ys = torch.cat([ys, next_id], dim=1)
        if next_id.item() == eos:
            break
    return ys[0, 1:]  # drop BOS

def _makes_repeated_trigram(seq_tensor, next_id_tensor):
    arr = seq_tensor.tolist()
    if len(arr) < 2: return False
    tri = (arr[-2], arr[-1], next_id_tensor.item())
    seen = set(zip(arr, arr[1:], arr[2:]))
    return tri in seen

def _source_bigrams(ids_tensor):
    arr = ids_tensor.tolist()
    return set(zip(arr, arr[1:]))

def beam_search_decode(model, src_ids, pad=0, bos=2, eos=3,
                       max_new=160, min_new=40, beam=6,
                       len_penalty=1.2, rep_penalty=1.25,
                       copy_bias=0.25, copy_bigram_bias=0.8,
                       keyword_bias=0.4, keyword_idsets=None,
                       banned_ids=None):
    """
    Beam search avec :
      - blocage d'EOS avant min_new
      - no-repeat trigram
      - rep_penalty (anti-bégaiement)
      - copy_bias (tokens présents dans la source)
      - copy_bigram_bias (tokens complétant un bigramme source)
      - keyword_bias (favorise les IDs des mots-clés détectés)
      - banned_ids (tokens bannis si absents de la source)
    """
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = (src == pad)
    src_token_set = set(src_ids.tolist())
    src_bigrams = _source_bigrams(src_ids)
    banned_ids = set(banned_ids or [])

    beams = [(torch.tensor([bos], device=device, dtype=torch.long), 0.0)]
    finished = []

    for step in range(max_new):
        candidates = []
        for ys, score in beams:
            if ys[-1].item() == eos:
                finished.append((ys, score)); continue

            tlen = ys.size(0)
            tgt_mask = torch.triu(torch.ones(tlen, tlen, device=device, dtype=torch.bool), diagonal=1)
            out = model.tf(
                model.pos_enc(model.src_emb(src) * (model.d_model ** 0.5)),
                model.pos_dec(model.tgt_emb(ys.unsqueeze(0)) * (model.d_model ** 0.5)),
                tgt_mask=tgt_mask, src_key_padding_mask=src_mask
            )
            logits = model.proj(out[:, -1, :])

            # 1) pas d'EOS avant min_new
            if step < min_new: logits[0, eos] = -1e9

            # 2) banlist
            if banned_ids:
                idx = torch.tensor(list(banned_ids), device=device, dtype=torch.long)
                logits[0, idx] = -1e9

            # 3) copy-bias token-level
            if copy_bias and copy_bias > 0:
                idx = torch.tensor(list(src_token_set), device=device, dtype=torch.long)
                logits[0, idx] += copy_bias

            # 4) copy-bias bigrammes
            if copy_bigram_bias and copy_bigram_bias > 0 and tlen >= 1:
                last = ys[-1].item()
                cont = [b for (a, b) in src_bigrams if a == last]
                if cont:
                    idx = torch.tensor(cont, device=device, dtype=torch.long)
                    logits[0, idx] += copy_bigram_bias

            # 5) keyword-bias
            if keyword_bias and keyword_bias > 0 and keyword_idsets:
                boost_ids = set().union(*keyword_idsets) if keyword_idsets else set()
                if boost_ids:
                    idx = torch.tensor(list(boost_ids), device=device, dtype=torch.long)
                    logits[0, idx] += keyword_bias

            # 6) pénalité de répétition
            for tok in ys.tolist():
                logits[0, tok] /= rep_penalty

            logprobs = torch.log_softmax(logits, dim=-1)
            topk = torch.topk(logprobs, beam, dim=-1)
            for k in range(beam):
                nxt = topk.indices[0, k]
                new_tokens = torch.cat([ys, nxt.view(1)], dim=0)

                # no-repeat trigram & anti-bégaiement (x x x)
                if _makes_repeated_trigram(ys, nxt): continue
                if new_tokens.size(0) >= 3 and (new_tokens[-1].item()==new_tokens[-2].item()==new_tokens[-3].item()): continue

                new_score = score + topk.values[0, k].item()
                candidates.append((new_tokens, new_score))

        if not candidates: break
        candidates.sort(key=lambda x: x[1] / (len(x[0]) ** len_penalty), reverse=True)
        beams = candidates[:beam]

    finished += beams
    finished.sort(key=lambda x: x[1] / (len(x[0]) ** len_penalty), reverse=True)
    return finished[0][0][1:]  # drop BOS

# --------------------- helpers modèle & préparation ---------------------
def build_model(sp, ckpt, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyTransformerSeq2Seq(
        vocab_size=sp.get_piece_size(), d_model=256, nhead=4, num_layers=4, ffn=1024
    ).to(device)
    state = torch.load(ckpt, map_location=device)
    # supporte best.pt | {"model":...} | {"ema":...}
    if isinstance(state, dict) and "ema" in state:
        model.load_state_dict(state["ema"], strict=False)
    elif isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"], strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.eval()
    return model

def to_src_ids(sp, text, max_src):
    ids = sp.encode(text or "", out_type=int)[:max_src - 1]
    return torch.tensor([sp.bos_id()] + ids, dtype=torch.long)

def _piece_ids(sp, piece: str):
    # essaie d'abord un id direct, sinon re-tokenize la chaîne
    i = sp.piece_to_id(piece)
    if i >= 0:
        return {i}
    return set(sp.encode(piece.replace("▁", " "), out_type=int) or [])

def _build_banned_ids(sp, source_text: str):
    """
    Bannis quelques termes récurrents d'hallucinations s'ils n'apparaissent pas dans la source.
    (liste courte pour rester sûre)
    """
    src_low = (source_text or "").lower()
    groups = [
        ("états-unis", ["États","Etats","Unis","USA"]),
        ("al-qaida", ["Al","Qaida","al","qaida"]),
        ("taliban", ["Taliban"]),
        ("afghanistan", ["Afghanistan"]),
        ("le monde", ["▁Monde","Monde"]),
    ]
    banned = set()
    for needle, pieces in groups:
        if needle not in src_low:
            for p in pieces:
                banned |= _piece_ids(sp, p)
    return banned

def _ids_for_phrase(sp, phrase: str):
    return set(sp.encode(phrase or "", out_type=int) or [])

def summarize_with(sp, model, text, max_src=512, max_new=160,
                   beam=6, len_penalty=1.2, rep_penalty=1.25,
                   min_new=40, copy_bias=0.25, copy_bigram_bias=0.8,
                   keyword_bias=0.4, max_sents=3,
                   fallback_extractive=True):
    src = to_src_ids(sp, text, max_src=max_src)

    # Prépare biais & bannis
    banned_ids = _build_banned_ids(sp, text)
    keywords = _extract_proper_keywords(text)
    keyword_idsets = [ _ids_for_phrase(sp, kw) for kw in keywords if kw ]

    if beam and beam > 1:
        out_ids = beam_search_decode(
            model, src,
            pad=sp.pad_id(), bos=sp.bos_id(), eos=sp.eos_id(),
            max_new=max_new, min_new=min_new,
            beam=beam, len_penalty=len_penalty, rep_penalty=rep_penalty,
            copy_bias=copy_bias, copy_bigram_bias=copy_bigram_bias,
            keyword_bias=keyword_bias, keyword_idsets=keyword_idsets,
            banned_ids=banned_ids
        )
    else:
        out_ids = greedy_decode(
            model, src,
            pad=sp.pad_id(), bos=sp.bos_id(), eos=sp.eos_id(),
            max_new=max_new, min_new=min_new
        )

    gen = sp.decode(out_ids.tolist())

    # Fallback si incohérence forte
    if fallback_extractive:
        jac = _content_jaccard(text, gen)
        suspicious_terms = ["États-Unis","Etats-Unis","USA","Al-Qaida","al-Qaïda","Taliban","Afghanistan","Le Monde"]
        bad = any((t.lower() in gen.lower()) and (t.lower() not in (text or "").lower()) for t in suspicious_terms)
        if jac < 0.10 or bad:
            gen = _extractive_summary(text, k=min(3, max_sents))

    return _postprocess_summary(gen, max_sents=max_sents)

# --------------------- lecture fichiers ---------------------
def read_pdf_text(path):
    try:
        import fitz  # PyMuPDF
    except Exception:
        raise RuntimeError("Pour lire un PDF, installe PyMuPDF : pip install pymupdf")
    with fitz.open(path) as doc:
        return "\n".join(p.get_text("text") for p in doc)

def read_docx_text(path):
    try:
        import docx  # python-docx
    except Exception:
        raise RuntimeError("Pour lire un DOCX, installe python-docx : pip install python-docx")
    d = docx.Document(path)
    parts = []
    for p in d.paragraphs:
        if p.text.strip():
            parts.append(p.text)
    for table in d.tables:
        for row in table.rows:
            parts.append(" ".join(cell.text for cell in row.cells))
    return "\n".join(parts)

# --------------------- sélection GUI ---------------------
def pick_local_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    root = tk.Tk(); root.withdraw()
    initial = os.getcwd()
    path = filedialog.askopenfilename(
        title="Choisir un fichier à résumer",
        initialdir=initial,
        filetypes=[
            ("Fichiers pris en charge", "*.txt *.pdf *.docx *.jsonl"),
            ("Word (.docx)", "*.docx"),
            ("PDF (.pdf)", "*.pdf"),
            ("Texte (.txt)", "*.txt"),
            ("JSON Lines (.jsonl)", "*.jsonl"),
            ("Tous les fichiers", "*.*"),
        ]
    )
    root.update(); root.destroy()
    return path or None

# --------------------- CLI / main ---------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="Texte à résumer si aucun fichier n’est choisi")
    ap.add_argument("--file", help="Chemin d’un .txt / .jsonl / .pdf / .docx (sinon fenêtre)")
    ap.add_argument("--column", default="src", help="Clé à lire dans un JSONL (défaut: src)")
    ap.add_argument("--limit", type=int, default=None, help="Nb max de lignes à traiter (JSONL)")
    ap.add_argument("--ckpt", default="artifacts/summarizer_v1/best_ema.pt")
    ap.add_argument("--spm",  default="artifacts/spm/spm.model")
    ap.add_argument("--max-src", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--min-new", type=int, default=40)
    ap.add_argument("--beam", type=int, default=6, help="0/1 = greedy ; ≥2 = beam search")
    ap.add_argument("--len-penalty", type=float, default=1.2)
    ap.add_argument("--rep-penalty", type=float, default=1.25)
    ap.add_argument("--copy-bias", type=float, default=0.25)
    ap.add_argument("--copy-bigram-bias", type=float, default=0.8)
    ap.add_argument("--keyword-bias", type=float, default=0.4)
    ap.add_argument("--max-sents", type=int, default=3, help="nb max de phrases en sortie")
    ap.add_argument("--device", default=None, help="'cuda' | 'cpu' | None (auto)")
    ap.add_argument("--no-fallback", action="store_true", help="désactive le fallback extractif")
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.spm)
    model = build_model(sp, args.ckpt, device=args.device)

    # Si rien passé → ouvre la boîte de dialogue
    path = args.file
    if not path and not args.text:
        path = pick_local_file()

    if path:
        if not os.path.exists(path):
            print(f"[ERR] Fichier introuvable: {path}", file=sys.stderr); sys.exit(1)

        base, ext = os.path.splitext(path)
        ext = ext.lower()
        if ext == ".doc":
            print("[ERR] Les .doc ne sont pas supportés (convertis en .docx ou .pdf).", file=sys.stderr)
            sys.exit(1)

        out_jsonl = base + "_preds.jsonl"
        out_txt   = base + "_resume.txt"

        if ext == ".jsonl":
            with open(path, "r", encoding="utf-8") as f, open(out_jsonl, "w", encoding="utf-8") as w:
                for i, line in enumerate(f):
                    if args.limit and i >= args.limit: break
                    ex = json.loads(line)
                    src_text = ex.get(args.column) or ex.get("text") or ex.get("src") or ""
                    if not src_text: continue
                    pred = summarize_with(
                        sp, model, src_text,
                        max_src=args.max_src, max_new=args.max_new,
                        beam=args.beam, len_penalty=args.len_penalty,
                        rep_penalty=args.rep_penalty, min_new=args.min_new,
                        copy_bias=args.copy_bias, copy_bigram_bias=args.copy_bigram_bias,
                        keyword_bias=args.keyword_bias, max_sents=args.max_sents,
                        fallback_extractive=not args.no_fallback
                    )
                    rec = {"src": src_text, "pred": pred}
                    if "tgt" in ex: rec["tgt"] = ex["tgt"]
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"✓ Résumés écrits dans {out_jsonl}")

        elif ext in (".txt", ".pdf", ".docx"):
            if ext == ".txt":
                txt = open(path, "r", encoding="utf-8").read()
            elif ext == ".pdf":
                txt = read_pdf_text(path)
            else:
                txt = read_docx_text(path)

            pred = summarize_with(
                sp, model, txt,
                max_src=args.max_src, max_new=args.max_new,
                beam=args.beam, len_penalty=args.len_penalty,
                rep_penalty=args.rep_penalty, min_new=args.min_new,
                copy_bias=args.copy_bias, copy_bigram_bias=args.copy_bigram_bias,
                keyword_bias=args.keyword_bias, max_sents=args.max_sents,
                fallback_extractive=not args.no_fallback
            )
            open(out_txt, "w", encoding="utf-8").write(pred)
            print(f"✓ Résumé écrit dans {out_txt}")

        else:
            print("[ERR] Extension non supportée (utilise .txt, .jsonl, .pdf, .docx)", file=sys.stderr)
            sys.exit(1)

    else:
        # Pas de fichier choisi → texte direct (ou exemple)
        txt = " ".join(args.text).strip() or \
              "La tour Eiffel est une tour de 330 mètres construite à Paris pour l'Exposition universelle de 1889. Elle est devenue un symbole de la capitale."
        print("SRC:", txt)
        print("GEN:", summarize_with(
            sp, model, txt,
            max_src=args.max_src, max_new=args.max_new,
            beam=args.beam, len_penalty=args.len_penalty,
            rep_penalty=args.rep_penalty, min_new=args.min_new,
            copy_bias=args.copy_bias, copy_bigram_bias=args.copy_bigram_bias,
            keyword_bias=args.keyword_bias, max_sents=args.max_sents,
            fallback_extractive=not args.no_fallback
        ))

if __name__ == "__main__":
    main()
