# train_sum.py
import os, json, math, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch import nn, optim
from tqdm import tqdm
import sentencepiece as spm
from models.tiny_transformer import TinyTransformerSeq2Seq

# ====== Hyperparams ======
MAX_SRC = 512
MAX_TGT = 160
BATCH_SIZE = 4

EPOCHS = 12
PATIENCE = 2

LR = 2e-4
BETAS = (0.9, 0.98)
WEIGHT_DECAY = 0.01
LABEL_SMOOTH = 0.05       # un peu moins pour affûter
DROPOUT = 0.25            # un poil plus de régul

ACCUM_STEPS = 4
WARMUP_STEPS = None
CLIP_NORM = 1.0

SPM_PATH = "artifacts/spm/spm.model"
TRAIN_JSONL = "data/sum_train.jsonl"
VALID_JSONL = "data/sum_valid.jsonl"
ARTIFACT_DIR = "artifacts/summarizer_v1"

# ====== Utils ======
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed(42)

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
    def store(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def copy_to(self, model):
        model.load_state_dict({**self.backup, **self.shadow} if hasattr(self, "backup") else {**model.state_dict(), **self.shadow}, strict=False)
    def apply_shadow(self, model):
        model.load_state_dict({**model.state_dict(), **self.shadow}, strict=False)

# ====== Dataset ======
class JsonlSum(Dataset):
    def __init__(self, path, sp, max_src=512, max_tgt=160):
        self.rows = [json.loads(l) for l in open(path, "r", encoding="utf-8")]
        self.sp = sp
        self.max_src = max_src; self.max_tgt = max_tgt
        self.BOS = sp.bos_id(); self.EOS = sp.eos_id(); self.PAD = sp.pad_id()
    def encode(self, text, max_len, add_eos=False):
        ids = self.sp.encode(text or "", out_type=int)[:max_len - 1]
        seq = [self.BOS] + ids
        if add_eos: seq.append(self.EOS)
        return torch.tensor(seq, dtype=torch.long)
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        src = self.encode(r["src"], self.max_src, add_eos=False)
        tgt = self.encode(r["tgt"], self.max_tgt, add_eos=True)
        return src, tgt

def collate(batch, pad_id):
    srcs, tgts = zip(*batch)
    dec_in = [t[:-1] for t in tgts]
    dec_tg = [t[1:]  for t in tgts]
    src = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
    di  = pad_sequence(dec_in, batch_first=True, padding_value=pad_id)
    dt  = pad_sequence(dec_tg, batch_first=True, padding_value=pad_id)
    src_mask = (src == pad_id); tgt_mask = (di == pad_id)
    return src, di, dt, src_mask, tgt_mask

# ====== Training ======
def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=SPM_PATH)
    PAD = sp.pad_id()

    train_set = JsonlSum(TRAIN_JSONL, sp, MAX_SRC, MAX_TGT)
    valid_set = JsonlSum(VALID_JSONL, sp, MAX_SRC, MAX_TGT)

    pin_mem = torch.cuda.is_available()
    train_dl = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem,
                          collate_fn=lambda b: collate(b, PAD))
    valid_dl = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem,
                          collate_fn=lambda b: collate(b, PAD))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTransformerSeq2Seq(
        vocab_size=sp.get_piece_size(),
        d_model=256, nhead=4, num_layers=4, ffn=1024, dropout=DROPOUT
    ).to(device)

    # reprise éventuelle
    ckpt_init = os.path.join(ARTIFACT_DIR, "best_ema.pt")
    if os.path.exists(ckpt_init):
        state = torch.load(ckpt_init, map_location=device)
        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        print(f"Resuming from weights: {ckpt_init}")

    opt = optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=LABEL_SMOOTH)

    # scheduler
    updates_per_epoch = math.ceil(len(train_dl) / max(1, ACCUM_STEPS))
    total_updates = max(1, EPOCHS * updates_per_epoch)
    warmup = WARMUP_STEPS if (WARMUP_STEPS and WARMUP_STEPS > 0) else max(200, int(0.05 * total_updates))
    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, (total_updates - warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # EMA des poids
    ema = EMA(model, decay=0.999)

    best_val = float("inf"); no_improve = 0
    V = sp.get_piece_size()

    for epoch in range(1, EPOCHS + 1):
        model.train(); run = 0.0; steps = 0
        opt.zero_grad(set_to_none=True)

        pbar = tqdm(train_dl, desc=f"Train {epoch}", leave=False)
        for i, (src, di, dt, sm, tm) in enumerate(pbar, start=1):
            src, di, dt, sm, tm = src.to(device), di.to(device), dt.to(device), sm.to(device), tm.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(src, di, src_pad=sm, tgt_pad=tm)
                loss = criterion(logits.reshape(-1, V), dt.reshape(-1))

            scaler.scale(loss / ACCUM_STEPS).backward()

            if i % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)  # === EMA update ===

            run += loss.item(); steps += 1
            if i % (ACCUM_STEPS * 10) == 0:
                lr_disp = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{(run/steps):.3f}", lr=f"{lr_disp:.2e}")

        # ===== Validation sur les poids EMA =====
        model.eval()
        # sauvegarde temporaire & swap vers shadow EMA
        ema.store(model); ema.apply_shadow(model)
        vrun = 0.0; vsteps = 0
        with torch.no_grad():
            for src, di, dt, sm, tm in valid_dl:
                src, di, dt, sm, tm = src.to(device), di.to(device), dt.to(device), sm.to(device), tm.to(device)
                logits = model(src, di, src_pad=sm, tgt_pad=tm)
                vloss = criterion(logits.reshape(-1, V), dt.reshape(-1))
                vrun += vloss.item(); vsteps += 1
        val = vrun / max(1, vsteps)
        # restaure les poids courants pour continuer l'entraînement
        model.load_state_dict(ema.backup, strict=False)

        print(f"Epoch {epoch} | train={(run/max(1,steps)):.4f} | valid(EMA)={val:.4f}")

        # ===== Checkpoints + Early stopping (sauvegarde EMA) =====
        torch.save({"model": model.state_dict(), "ema": {k: v.cpu() for k,v in ema.shadow.items()}},
                   os.path.join(ARTIFACT_DIR, f"epoch{epoch}.pt"))

        if val < best_val - 1e-4:
            best_val = val; no_improve = 0
            torch.save({"model": model.state_dict(),
                        "ema": {k: v.cpu() for k,v in ema.shadow.items()}},
                       os.path.join(ARTIFACT_DIR, "best_ema.pt"))
            print("✓ best (EMA) updated")
        else:
            no_improve += 1
            print(f"(no improve {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("Early stopping.")
                break

    print(f"Best valid(EMA) loss: {best_val:.4f} | checkpoint: {os.path.join(ARTIFACT_DIR, 'best_ema.pt')}")

if __name__ == "__main__":
    main()
