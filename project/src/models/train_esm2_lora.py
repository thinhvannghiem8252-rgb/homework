"""
单卡微调 ESM-2 650M + PEFT LoRA 远源 IS110/IS1111 转座酶三分类器（v4.0）。
三分类标签：OTHER_OR_NEG (0, 含 IS200/605 TnpB、普通 DDE、RuvC 与截断片段) / IS110 (1) / IS1111 (2)。
适配 16 GB A40-16Q：默认 batch_size=4 + grad_accum=8（等效 batch 32）+ 梯度检查点，峰值显存约 6–7 GB；
数据须先经 MMseqs2 30% 一致性聚类切分，且已剔除与 Layer 3 新 50 例金标准一致性 >=30% 的全部簇。
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
LABEL2ID = {"OTHER_OR_NEG": 0, "IS110": 1, "IS1111": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_hf_dataset(csv_path: str, tokenizer, max_len: int = 768) -> Dataset:
    df = pd.read_csv(csv_path)
    df["labels"] = df["label"].map(LABEL2ID)
    if df["labels"].isna().any():
        bad = df[df["labels"].isna()]["label"].unique().tolist()
        raise ValueError(f"Unknown labels found in {csv_path}: {bad}")
    ds = Dataset.from_pandas(df[["sequence", "labels"]], preserve_index=False)

    def tokenize_fn(batch):
        return tokenizer(batch["sequence"], truncation=True, max_length=max_len, padding=False)

    return ds.map(tokenize_fn, batched=True, remove_columns=["sequence"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}


def main():
    parser = argparse.ArgumentParser(description="IS-RNA-Scout v4.0 ESM-2 650M LoRA 三分类训练")
    parser.add_argument("--train_csv", default="data/splits/train_30.csv")
    parser.add_argument("--val_csv", default="data/splits/val_30.csv")
    parser.add_argument("--output_dir", default="models/esm2_650m_lora")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4, help="16 GB VRAM 安全微批大小")
    parser.add_argument("--grad_accum", type=int, default=8, help="保持等效批大小 32")
    parser.add_argument("--max_len", type=int, default=768)
    args_cli = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.bfloat16,
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = load_hf_dataset(args_cli.train_csv, tokenizer, max_len=args_cli.max_len)
    val_ds = load_hf_dataset(args_cli.val_csv, tokenizer, max_len=args_cli.max_len)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    train_args = TrainingArguments(
        output_dir=args_cli.output_dir,
        per_device_train_batch_size=args_cli.batch_size,
        per_device_eval_batch_size=max(8, args_cli.batch_size * 2),
        gradient_accumulation_steps=args_cli.grad_accum,
        learning_rate=3e-4,
        num_train_epochs=args_cli.epochs,
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=42,
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    pred_out = trainer.predict(val_ds)
    preds = np.argmax(pred_out.predictions, axis=-1)
    y_true = pred_out.label_ids
    macro_f1 = float(f1_score(y_true, preds, average="macro"))
    cls_report = classification_report(
        y_true, preds, target_names=[ID2LABEL[0], ID2LABEL[1], ID2LABEL[2]], output_dict=True
    )
    cm = confusion_matrix(y_true, preds).tolist()
    val_summary = {
        "val_macro_f1": round(macro_f1, 4),
        "classification_report": cls_report,
        "confusion_matrix_order": [ID2LABEL[0], ID2LABEL[1], ID2LABEL[2]],
        "confusion_matrix": cm,
        "log_history": trainer.state.log_history,
    }
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("logs/esm2_val_report.json").write_text(json.dumps(val_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    best_dir = f"{args_cli.output_dir}_best"
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"[DONE] Saved v4.0 ESM-2 650M LoRA adapter to {best_dir} | val_30 Macro-F1 = {macro_f1:.4f}")


if __name__ == "__main__":
    main()
