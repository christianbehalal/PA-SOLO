# summarizer_runtime.py
import re, unicodedata, json, torch, sentencepiece as spm
from models.tiny_transformer import TinyTransformerSeq2Seq

_FR_STOPS = {"le","la","les","un","une","des","du","de","d","au","aux","et","ou","mais",
    "en","dans","sur","sous","avec","sans","pour","par","à","a","est","sont",
    "il","ils","elle","elles","on","nous","vous","ce","cet","cette","ces","qui",
    "que","quoi","dont","où","ne","pas","plus","moins","se","sa","son","ses",
    "leur","leurs","l","y","aujourd","hui"}

def _split_sentences(text:str):
    text = re.sub(r"\s+"," ",(text or "").strip())
    s = re.split(r"(?<=[\.\!\?…])\s+(?=[A-ZÉÈÀÂÊÎÔÛÇ0-9])", text)
    return [t.strip() for t in s if t.strip()]

def _normalize_fr(s:str)->str:
    if not s: return s
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+"," ", s).strip()
    s = re.sub(r"\blors\s+(du\s+)?14\s+juillet\b","lors du 14 juillet",s,flags=re.IGNORECASE)
    s = re.sub(r"\bRevue Nationale Stratégique\b", "Revue nationale stratégique", s)
    s = re.sub(r"\s+([;:\?!])", r"\1", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s*\.\s*", ". ", s)
    return s.strip()

def _postprocess_summary(text:str, max_sents:int=3)->str:
    text = _normalize_fr(text)
    sents = _split_sentences(text)
    sents = [t[0].upper()+t[1:] if t else t for t in sents]
    return " ".join(sents[:max_sents]) or text

def _content_jaccard(a:str,b:str):
    tok=lambda t:{w.lower() for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+",t or "") if w.lower() not in _FR_STOPS and len(w)>2}
    A,B=tok(a),tok(b)
    if not A or not B: return 0.0
    return len(A&B)/len(A|B)

def _extract_proper_keywords(source:str,max_len=4):
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-’']+", unicodedata.normalize("NFKC", source or ""))
    joiners = {"de","des","du","la","le","les","et","d’","d'","à","aux","au"}
    spans=[]; i=0
    while i<len(words):
        w=words[i]
        if w and w[0].isupper():
            cur=[w]; j=i+1
            while j<len(words) and len(cur)<max_len:
                nxt=words[j]
                if nxt and (nxt[0].isupper() or nxt.lower() in joiners):
                    cur.append(nxt); j+=1
                else: break
            if len(cur)>=2: spans.append(" ".join(cur))
            i=j
        else: i+=1
    spans = sorted(set(" ".join(s.split()) for s in spans), key=len, reverse=True)
    return spans[:20]

def _extractive_summary(text:str,k:int=3)->str:
    sents=_split_sentences(text or "")
    if not sents: return (text or "").strip()
    freq={}
    for s in sents:
        for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+", s.lower()):
            if len(w)<=2 or w in _FR_STOPS: continue
            freq[w]=freq.get(w,0)+1
    def score(sent): return sum(freq.get(w.lower(),0) for w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ\-']+",sent))
    ranked=sorted(((score(s),i,s) for i,s in enumerate(sents)), key=lambda t:(-t[0],t[1]))
    top=sorted(ranked[:k], key=lambda t:t[1])
    return _normalize_fr(" ".join(s for _,_,s in top))

def greedy_decode(model, src_ids, pad=0,bos=2,eos=3,max_new=180,min_new=40):
    device = next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask = (src==pad)
    ys = torch.tensor([[bos]], dtype=torch.long, device=device)
    for t in range(max_new):
        tlen=ys.size(1)
        tgt_mask = torch.triu(torch.ones(tlen,tlen,device=device,dtype=torch.bool), diagonal=1)
        out = model.tf(
            model.pos_enc(model.src_emb(src)*(model.d_model**0.5)),
            model.pos_dec(model.tgt_emb(ys)*(model.d_model**0.5)),
            tgt_mask=tgt_mask, src_key_padding_mask=src_mask
        )
        logits = model.proj(out[:,-1,:])
        if t<min_new: logits[0,eos] = -1e9
        nxt = torch.argmax(logits, dim=-1, keepdim=True)
        ys = torch.cat([ys, nxt], dim=1)
        if nxt.item()==eos: break
    return ys[0,1:]

def _makes_repeated_trigram(seq_tensor, next_id_tensor):
    arr=seq_tensor.tolist()
    if len(arr)<2: return False
    tri=(arr[-2],arr[-1],next_id_tensor.item())
    seen=set(zip(arr,arr[1:],arr[2:]))
    return tri in seen

def _source_bigrams(ids_tensor):
    arr=ids_tensor.tolist()
    return set(zip(arr,arr[1:]))

def beam_search_decode(model, src_ids, pad=0,bos=2,eos=3,
                       max_new=160,min_new=40,beam=6,
                       len_penalty=1.2, rep_penalty=1.25,
                       copy_bias=0.25, copy_bigram_bias=0.8,
                       keyword_bias=0.4, keyword_idsets=None, banned_ids=None):
    device=next(model.parameters()).device
    src = src_ids.unsqueeze(0).to(device)
    src_mask=(src==pad)
    src_token_set=set(src_ids.tolist())
    src_bigrams=_source_bigrams(src_ids)
    banned_ids=set(banned_ids or [])
    beams=[(torch.tensor([bos],device=device,dtype=torch.long),0.0)]
    finished=[]
    for step in range(max_new):
        cand=[]
        for ys,score in beams:
            if ys[-1].item()==eos: finished.append((ys,score)); continue
            tlen=ys.size(0)
            tgt_mask=torch.triu(torch.ones(tlen,tlen,device=device,dtype=torch.bool), diagonal=1)
            out=model.tf(
                model.pos_enc(model.src_emb(src)*(model.d_model**0.5)),
                model.pos_dec(model.tgt_emb(ys.unsqueeze(0))*(model.d_model**0.5)),
                tgt_mask=tgt_mask, src_key_padding_mask=src_mask
            )
            logits=model.proj(out[:,-1,:])
            if step<min_new: logits[0,eos] = -1e9
            if banned_ids:
                idx=torch.tensor(list(banned_ids),device=device,dtype=torch.long)
                logits[0,idx] = -1e9
            if copy_bias>0:
                idx=torch.tensor(list(src_token_set),device=device,dtype=torch.long)
                logits[0,idx] += copy_bias
            if copy_bigram_bias>0 and tlen>=1:
                last=ys[-1].item()
                cont=[b for (a,b) in src_bigrams if a==last]
                if cont:
                    idx=torch.tensor(cont,device=device,dtype=torch.long)
                    logits[0,idx] += copy_bigram_bias
            if keyword_bias>0 and keyword_idsets:
                boost=set().union(*keyword_idsets)
                if boost:
                    idx=torch.tensor(list(boost),device=device,dtype=torch.long)
                    logits[0,idx] += keyword_bias
            for tok in ys.tolist():
                logits[0,tok] /= rep_penalty
            logp=torch.log_softmax(logits,dim=-1)
            topk=torch.topk(logp, beam, dim=-1)
            for k in range(beam):
                nxt=topk.indices[0,k]
                new_tokens=torch.cat([ys, nxt.view(1)], dim=0)
                if _makes_repeated_trigram(ys,nxt): continue
                if new_tokens.size(0)>=3 and (new_tokens[-1].item()==new_tokens[-2].item()==new_tokens[-3].item()): continue
                cand.append((new_tokens, score+topk.values[0,k].item()))
        if not cand: break
        cand.sort(key=lambda x: x[1]/(len(x[0])**len_penalty), reverse=True)
        beams=cand[:beam]
    finished+=beams
    finished.sort(key=lambda x: x[1]/(len(x[0])**len_penalty), reverse=True)
    return finished[0][0][1:]

def _piece_ids(sp, piece:str):
    i=sp.piece_to_id(piece)
    if i>=0: return {i}
    return set(sp.encode(piece.replace("▁"," "), out_type=int) or [])

def _build_banned_ids(sp, source_text:str):
    src_low=(source_text or "").lower()
    groups=[
        ("états-unis",["États","Etats","Unis","USA"]),
        ("al-qaida",["Al","Qaida","al","qaida"]),
        ("taliban",["Taliban"]),
        ("afghanistan",["Afghanistan"]),
        ("le monde",["▁Monde","Monde"]),
    ]
    banned=set()
    for needle,pieces in groups:
        if needle not in src_low:
            for p in pieces: banned |= _piece_ids(sp,p)
    return banned

def _ids_for_phrase(sp, phrase:str):
    return set(sp.encode(phrase or "", out_type=int) or [])

def summarize_with(sp, model, text, max_src=512, max_new=160,
                   beam=6, len_penalty=1.2, rep_penalty=1.25,
                   min_new=40, copy_bias=0.25, copy_bigram_bias=0.8,
                   keyword_bias=0.4, max_sents=3, fallback_extractive=True):
    src_ids = torch.tensor([sp.bos_id()] + sp.encode(text or "", out_type=int)[:max_src-1], dtype=torch.long)
    banned_ids = _build_banned_ids(sp, text)
    keywords = _extract_proper_keywords(text)
    keyword_idsets=[_ids_for_phrase(sp,kw) for kw in keywords if kw]
    if beam and beam>1:
        out_ids=beam_search_decode(model, src_ids, pad=sp.pad_id(), bos=sp.bos_id(), eos=sp.eos_id(),
                                   max_new=max_new, min_new=min_new, beam=beam,
                                   len_penalty=len_penalty, rep_penalty=rep_penalty,
                                   copy_bias=copy_bias, copy_bigram_bias=copy_bigram_bias,
                                   keyword_bias=keyword_bias, keyword_idsets=keyword_idsets,
                                   banned_ids=banned_ids)
    else:
        out_ids=greedy_decode(model, src_ids, pad=sp.pad_id(), bos=sp.bos_id(), eos=sp.eos_id(),
                              max_new=max_new, min_new=min_new)
    gen = sp.decode(out_ids.tolist())
    if fallback_extractive:
        jac=_content_jaccard(text, gen)
        suspicious=["États-Unis","Etats-Unis","USA","Al-Qaida","al-Qaïda","Taliban","Afghanistan","Le Monde"]
        bad=any((t.lower() in gen.lower()) and (t.lower() not in (text or "").lower()) for t in suspicious)
        if jac<0.10 or bad:
            gen=_extractive_summary(text, k=min(3,max_sents))
    return _postprocess_summary(gen, max_sents=max_sents)

def build_model(sp, ckpt, device=None):
    if device is None:
        device="cuda" if torch.cuda.is_available() else "cpu"
    model=TinyTransformerSeq2Seq(
        vocab_size=sp.get_piece_size(), d_model=256, nhead=4, num_layers=4, ffn=1024
    ).to(device)
    state=torch.load(ckpt, map_location=device)
    if isinstance(state,dict) and "ema" in state: state=state["ema"]
    elif isinstance(state,dict) and "model" in state: state=state["model"]
    # hotfix vocab mismatch 16k↔32k
    ckpt_vocab=None
    if isinstance(state,dict) and "src_emb.weight" in state:
        ckpt_vocab = state["src_emb.weight"].shape[0]
    sp_vocab = sp.get_piece_size()
    if ckpt_vocab is not None and ckpt_vocab!=sp_vocab and isinstance(state,dict):
        print(f"[WARN] vocab mismatch: ckpt={ckpt_vocab} vs spm={sp_vocab} -> reinit embeddings/proj")
        for k in ["src_emb.weight","tgt_emb.weight","proj.weight","proj.bias"]:
            if k in state: del state[k]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

# --- IO helpers (sans Tkinter) ---
def read_pdf_text(path):
    import fitz
    with fitz.open(path) as doc:
        return "\n".join(p.get_text("text") for p in doc)

def read_docx_text(path):
    import docx
    d=docx.Document(path)
    parts=[]
    for p in d.paragraphs:
        if p.text.strip(): parts.append(p.text)
    for t in d.tables:
        for row in t.rows:
            parts.append(" ".join(c.text for c in row.cells))
    return "\n".join(parts)
