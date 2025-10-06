# scripts/train_spm.py
import json, os, tempfile, sentencepiece as spm

os.makedirs("artifacts/spm", exist_ok=True)

def stream_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            src = (ex.get("src") or "").strip()
            tgt = (ex.get("tgt") or "").strip()
            if src: yield src
            if tgt: yield tgt

# Concatène un corpus
with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as w:
    for txt in stream_jsonl("data/sum_train.jsonl"):
        w.write(txt + "\n")
    tmp = w.name

# Tokenizer BPE 32k (meilleure couverture FR)
spm.SentencePieceTrainer.train(
    input=tmp,
    model_prefix="artifacts/spm/spm",
    vocab_size=32000,
    model_type="bpe",
    character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3
)
print("✓ Tokenizer entraîné -> artifacts/spm/spm.model")
