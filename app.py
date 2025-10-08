# app.py — UI simplifiée + feedback positif/négatif + contenu de fichier intégré

import os
import inspect
from typing import List, Tuple
from flask import Flask, request, jsonify, render_template_string

# --- Résumeur ---
from infer_sum import build_model as build_summarizer, summarize_with as summarize_seq2seq
import sentencepiece as spm
import torch

# --- QG mT5 ---
from inference.infer_qg import build_qg, generate_qg, load_text_from_file as load_qg_file

# ======================================================================================
# Chemins
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SPM_PATH  = os.environ.get("SPM_PATH",  os.path.join(BASE_DIR, "artifacts", "spm", "spm.model"))
CKPT_PATH = os.environ.get("CKPT_PATH", os.path.join(BASE_DIR, "artifacts", "summarizer_v1", "best_ema.pt"))
QG_DIR    = os.environ.get("QG_DIR",    os.path.join(BASE_DIR, "artifacts", "qg_mt5"))

# ======================================================================================
# Chargements
device = "cuda" if torch.cuda.is_available() else "cpu"

sp = spm.SentencePieceProcessor(model_file=SPM_PATH)
summarizer = build_summarizer(sp, CKPT_PATH, device=device)

tok_qg, model_qg, qg_device = build_qg(QG_DIR, device=device)

# ======================================================================================
# Helpers

ALLOWED_EXT = {".txt", ".pdf", ".docx"}

def read_uploaded_text(file_storage) -> str:
    """Lit le contenu d'un fichier uploadé et le renvoie sous forme de texte brut."""
    if file_storage is None:
        return ""
    name = file_storage.filename or ""
    _, ext = os.path.splitext(name.lower())
    if ext not in ALLOWED_EXT:
        raise RuntimeError(f"Format non supporté: {ext}")
    tmp_path = os.path.join(BASE_DIR, "_tmp_upload" + ext)
    file_storage.save(tmp_path)
    txt = load_qg_file(tmp_path)
    try:
        os.remove(tmp_path)
    except Exception:
        pass
    return (txt or "").strip()

def call_summarize_adapter(
    text: str,
    min_new: int,
    max_new: int,
    beams: int,
    len_pen: float,
    rep_pen: float,
    copy_bias: float,
    model,
    sp,
    device: str,
):
    sig = inspect.signature(summarize_seq2seq)
    params = set(sig.parameters.keys())
    cand = {
        "text": text, "src_text": text, "input_text": text,
        "min_new": min_new, "min_new_tokens": min_new, "min_length": min_new,
        "max_new": max_new, "max_new_tokens": max_new, "max_length": max_new,
        "beam": beams, "beams": beams, "num_beams": beams,
        "len_pen": len_pen, "len_penalty": len_pen, "length_penalty": len_pen,
        "rep_pen": rep_pen, "repetition_penalty": rep_pen,
        "copy_bias": copy_bias, "copy_alpha": copy_bias, "copy_bias_alpha": copy_bias,
        "model": model, "sp": sp, "device": device,
    }
    kwargs = {k: v for k, v in cand.items() if k in params}
    return summarize_seq2seq(**kwargs)

# ======================================================================================
# Front-end HTML

app = Flask(__name__)

HTML = r"""
<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>PA-SOLO — Résumé & Questions</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  :root { --bg:#0b1220; --card:#101827; --border:#1f2a44; --text:#e6edf3; --muted:#9aa7bd; --accent:#3b82f6; --ok:#86efac; --err:#fca5a5; }
  body{ background:var(--bg); color:var(--text); font-family:Inter,system-ui,Segoe UI,Roboto,Ubuntu,sans-serif; margin:0; padding:24px; }
  .wrap{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }
  .card{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2{ margin:0 0 12px 0 }
  textarea{ width:100%; min-height:180px; background:var(--bg); color:var(--text);
            border:1px solid var(--border); border-radius:10px; padding:10px; resize:vertical }
  input[type=file]{ color:var(--text) }
  .row{ display:flex; gap:10px; margin:10px 0; align-items:center }
  .full{ width:100% }
  .btn{ background:var(--accent); border:1px solid var(--accent); color:white; border-radius:10px; padding:10px 14px; cursor:pointer }
  .btn:disabled{ opacity:.6; cursor:not-allowed }
  .ghost{ background:transparent; border:1px solid var(--border); color:var(--text); cursor:pointer }
  .muted{ font-size:12px; color:var(--muted); margin-top:6px }
  pre{ white-space:pre-wrap; background:var(--bg); border:1px solid var(--border); border-radius:10px; padding:10px; }
  .ok{ color:var(--ok) } .err{ color:var(--err) }
  .loader{ font-size:14px; color:var(--muted); margin:6px 0 }
  @media (max-width:1100px){ .wrap{ grid-template-columns:1fr } }
</style>
</head>
<body>
<div class="wrap">

  <!-- Résumé -->
  <div class="card">
    <h2>Résumer un texte</h2>
    <textarea id="sum_text" placeholder="Collez votre texte ici..."></textarea>
    <div class="row"><input id="sum_file" type="file" class="full" /></div>
    <div class="row">
      <button id="btn_sum" class="btn" onclick="summarize()">Résumer</button>
      <button class="ghost" onclick="clearSum()">Effacer</button>
    </div>
    <div id="sum_loader" class="loader" style="display:none">⏳ Préparation du résumé…</div>
    <div class="muted">SPM: {{ spm }} · CKPT: {{ ckpt }}</div>
    <pre id="sum_out"></pre>
    <div id="sum_feedback" class="row" style="display:none">
      <button class="ghost" onclick="sendFeedback('summary', true)">👍 Pertinent</button>
      <button class="ghost" onclick="sendFeedback('summary', false)">👎 Pas pertinent</button>
    </div>
  </div>

  <!-- Questions -->
  <div class="card">
    <h2>Générer des questions</h2>
    <textarea id="qg_text" placeholder="Collez votre texte ici..."></textarea>
    <div class="row"><input id="qg_file" type="file" class="full" /></div>
    <div class="row">
      <button id="btn_qg" class="btn" onclick="genQG()">Générer</button>
      <button class="ghost" onclick="clearQG()">Effacer</button>
    </div>
    <div id="qg_loader" class="loader" style="display:none">⏳ Génération des questions…</div>
    <div class="muted">QG dir: {{ qgdir }} (fallback: google/mt5-small)</div>
    <pre id="qg_out"></pre>
    <div id="qg_feedback" class="row" style="display:none">
      <button class="ghost" onclick="sendFeedback('qg', true)">👍 Pertinent</button>
      <button class="ghost" onclick="sendFeedback('qg', false)">👎 Pas pertinent</button>
    </div>
  </div>

</div>

<script>
let lastSummaryInput = "";
let lastQGInput = "";

async function summarize(){
  const btn = document.getElementById('btn_sum');
  const loader = document.getElementById('sum_loader');
  const out = document.getElementById('sum_out');
  const txt = document.getElementById('sum_text').value;
  const fileInput = document.getElementById('sum_file');
  const fb = document.getElementById('sum_feedback');
  fb.style.display = 'none';
  btn.disabled = true; loader.style.display = 'block'; out.textContent = '';

  const form = new FormData();
  form.append('text', txt);
  if (fileInput.files.length) form.append('file', fileInput.files[0]);

  try{
    const r = await fetch('/summarize', {method:'POST', body:form});
    const data = await r.json();
    if(data.error){
      out.textContent = "Erreur: " + JSON.stringify(data.error, null, 2); out.className='err';
    } else {
      out.textContent = data.summary;
      out.className='ok';
      fb.style.display = 'flex';
      lastSummaryInput = data.input_text || txt;
    }
  }catch(e){
    out.textContent = "Erreur: " + e; out.className='err';
  }finally{
    btn.disabled = false; loader.style.display = 'none';
  }
}

async function genQG(){
  const btn = document.getElementById('btn_qg');
  const loader = document.getElementById('qg_loader');
  const out = document.getElementById('qg_out');
  const txt = document.getElementById('qg_text').value;
  const fileInput = document.getElementById('qg_file');
  const fb = document.getElementById('qg_feedback');
  fb.style.display = 'none';
  btn.disabled = true; loader.style.display = 'block'; out.textContent = '';

  const form = new FormData();
  form.append('text', txt);
  if (fileInput.files.length) form.append('file', fileInput.files[0]);

  try{
    const r = await fetch('/qg', {method:'POST', body: form});
    const data = await r.json();
    if(data.error){
      out.textContent = "Erreur: " + JSON.stringify(data.error, null, 2); out.className='err';
    } else {
      let s = "";
      data.items.forEach((it)=>{ s += `• ${it.question}\n`; });
      out.textContent = s.trim(); out.className='ok'; fb.style.display = 'flex';
      lastQGInput = data.input_text || txt;
    }
  }catch(e){
    out.textContent = "Erreur: " + e; out.className='err';
  }finally{
    btn.disabled = false; loader.style.display = 'none';
  }
}

async function sendFeedback(type, isPositive){
  const inputText = type === 'summary' ? lastSummaryInput : lastQGInput;
  const outputText = type === 'summary' ? document.getElementById('sum_out').textContent : document.getElementById('qg_out').textContent;
  const endpoint = isPositive ? '/feedback/positive' : '/feedback/negative';

  const body = {
    type: type,
    input_text: inputText,
    output: outputText,
    user_comment: "",
    latency_ms: 0,
    app_version: "v1.0.0"
  };

  try{
    const r = await fetch(endpoint, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
    const data = await r.json();
    if(data.status==="ok") alert(isPositive ? "✅ Feedback positif enregistré !" : "❌ Feedback négatif enregistré !");
    else alert("Erreur: " + JSON.stringify(data));
  }catch(e){ alert("Erreur d’envoi du feedback: " + e); }
}

function clearSum(){ document.getElementById('sum_text').value=''; document.getElementById('sum_file').value=''; document.getElementById('sum_out').textContent=''; document.getElementById('sum_feedback').style.display='none'; }
function clearQG(){ document.getElementById('qg_text').value=''; document.getElementById('qg_file').value=''; document.getElementById('qg_out').textContent=''; document.getElementById('qg_feedback').style.display='none'; }
</script>
</body>
</html>
"""

# ======================================================================================
# Routes Flask

@app.route("/")
def index():
    return render_template_string(HTML, spm=SPM_PATH, ckpt=CKPT_PATH, qgdir=QG_DIR)

@app.route("/summarize", methods=["POST"])
def do_summarize():
    try:
        text = (request.form.get("text") or "").strip()
        filename = None
        if "file" in request.files and request.files["file"].filename:
            filename = request.files["file"].filename
            extracted = read_uploaded_text(request.files["file"])
            text = f"{filename}\n{extracted}"  # on concatène nom + texte
        if not text:
            return jsonify(error="Texte vide"), 400

        pred = call_summarize_adapter(text, 60, 180, 8, 1.2, 1.5, 0.6, summarizer, sp, device)
        return jsonify(summary=pred, input_text=text)
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/qg", methods=["POST"])
def do_qg():
    try:
        text = (request.form.get("text") or "").strip()
        filename = None
        if "file" in request.files and request.files["file"].filename:
            filename = request.files["file"].filename
            extracted = read_uploaded_text(request.files["file"])
            text = f"{filename}\n{extracted}"
        if not text:
            return jsonify(error="Texte vide"), 400

        qa: List[Tuple[str, str]] = generate_qg(text, n=5, beams=4, answers=None, tokenizer=tok_qg, model=model_qg, device=qg_device)
        items = [{"question": q, "answer": a} for (q, a) in qa]
        return jsonify(items=items, input_text=text)
    except Exception as e:
        return jsonify(error=str(e)), 500

# ======================================================================================
# Feedback blueprint
from feedback import bp as feedback_bp
app.register_blueprint(feedback_bp)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=False)
