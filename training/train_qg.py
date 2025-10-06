# training/train_qg.py
# Fine-tuning mT5 (ou tout modèle seq2seq compatible) pour la génération de questions FR.

import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any, Union

import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# ---------- CLI ----------
def build_parser():
    ap = argparse.ArgumentParser(description="Fine-tune mT5 pour la génération de questions (FR).")
    ap.add_argument("--model", type=str, required=True, help="Ex: google/mt5-small")
    ap.add_argument("--train", type=str, required=True, help="data/qg_train.jsonl")
    ap.add_argument("--valid", type=str, required=True, help="data/qg_valid.jsonl")
    ap.add_argument("--out",   type=str, required=True, help="Dossier de sortie (artifacts/qg_mt5_small)")

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch",  type=int, default=1, help="per_device_train_batch_size")
    ap.add_argument("--accum",  type=int, default=32, help="gradient_accumulation_steps (batch effectif=batch*accum)")
    ap.add_argument("--lr",     type=float, default=1e-4)

    ap.add_argument("--max-src", type=int, default=512)
    ap.add_argument("--max-tgt", type=int, default=64)

    ap.add_argument("--warmup", type=int, default=800, help="warmup_steps (0 pour désactiver)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--weight-decay",   type=float, default=0.0)

    ap.add_argument("--early-stop", type=int, default=2, help="patience d'early stopping (en évaluations)")
    ap.add_argument("--save-steps", type=int, default=200, help="fréquence de sauvegarde & d'évaluation (en steps)")
    ap.add_argument("--no-safe", action="store_true", help="sauve en .bin (désactive safetensors) -> recommandé sur mT5")
    ap.add_argument("--resume", type=str, default=None, help="checkpoint à reprendre (dossier)")

    ap.add_argument("--fp16", action="store_true", help="Active fp16 (GPU uniquement)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    return ap


# ---------- Prétraitement ----------
def make_preprocess(tokenizer, max_src: int, max_tgt: int):
    # On ne pad pas ici: le DataCollator s'en charge. On tronque seulement.
    def preprocess(batch):
        model_inputs = tokenizer(
            batch["src"],
            truncation=True,
            max_length=max_src,
            add_special_tokens=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                batch["tgt"],
                truncation=True,
                max_length=max_tgt,
                add_special_tokens=True,
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    return preprocess


# ---------- (Optionnel) Métriques ROUGE si evaluate est dispo ----------
def build_compute_metrics(tokenizer):
    try:
        import evaluate
        rouge = evaluate.load("rouge")

        def _postprocess_text(preds, labels):
            preds = [p.strip() for p in preds]
            labels = [l.strip() for l in labels]
            return preds, labels

        def compute_metrics(eval_pred):
            preds, labels = eval_pred
            if isinstance(preds, tuple):
                preds = preds[0]
            decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
            # Remplacer -100 par le pad_token_id puis décoder
            labels = [[(l if l != -100 else tokenizer.pad_token_id) for l in label] for label in labels]
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

            decoded_preds, decoded_labels = _postprocess_text(decoded_preds, decoded_labels)
            result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
            # On garde surtout rougeL (proxy de qualité)
            result = {k: round(v * 100, 2) for k, v in result.items()}
            return result

        return compute_metrics
    except Exception:
        # Pas de dépendances => on évalue uniquement par la loss
        return None


# ---------- Main ----------
def main():
    args = build_parser().parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"[INFO] chargement modèle: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    # Dataset JSONL -> {src:str, tgt:str}
    data_files = {"train": args.train, "validation": args.valid}
    ds = load_dataset("json", data_files=data_files)

    # Prétraitement
    preprocess = make_preprocess(tokenizer, args.max_src, args.max_tgt)
    ds = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

    # Data collator (gère le padding + labels à -100)
    collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding="longest")

    # Métriques (facultatif)
    compute_metrics = build_compute_metrics(tokenizer)

    # TrainingArguments
    # Remarque: `evaluation_strategy` est encore valide (deprecation warning) ; on renseigne aussi `eval_strategy`.
    training_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=max(1, args.batch),
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,

        evaluation_strategy="steps",
        eval_strategy="steps",               # nouveau nom (certaines versions l'acceptent déjà)
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,

        warmup_steps=max(0, args.warmup),
        label_smoothing_factor=args.label_smoothing,
        weight_decay=args.weight_decay,

        logging_steps=max(50, args.save_steps // 5),
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        fp16=args.fp16,
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=False,  # évite le warning sur CPU
        report_to="none",

        save_safetensors=not args.no_safe,   # <-- clé: désactiver safetensors si --no-safe
    )

    # Callbacks
    callbacks = []
    if args.early_stop and args.early_stop > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop, early_stopping_threshold=0.0))

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    # Entraînement (reprise si demandé)
    trainer.train(resume_from_checkpoint=args.resume)

    # Sauvegarde finale
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print("[OK] Entraînement terminé. Modèle sauvé dans ->", args.out)


if __name__ == "__main__":
    main()
