"""
Arabic Sentiment Analysis: TF-IDF baseline vs fine-tuned CAMeLBERT.
Run on Colab (GPU):  python train.py
Use your own CSV:    python train.py --csv data.csv   (columns: text,label with 0/1)
"""
import argparse
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from datasets import Dataset, load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

MODEL_NAME = "CAMeL-Lab/bert-base-arabic-camelbert-mix"
LABELS = ["negative", "positive"]

p = argparse.ArgumentParser()
p.add_argument("--csv", default=None, help="optional CSV with text,label columns")
p.add_argument("--max_samples", type=int, default=None, help="subsample for fast tests")
p.add_argument("--epochs", type=int, default=3)
args, _ = p.parse_known_args()  # ignore Jupyter/Colab's extra '-f ...' argument


def load_data():
    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        ds = None  # try the normal load first, then the parquet versions of the dataset
        for kw in ({}, {"revision": "refs/convert/parquet"}, {"revision": "refs/pr/2"}):
            try:
                ds = load_dataset("hadyelsahar/ar_res_reviews", split="train", **kw)
                break
            except Exception as e:
                print(f"load_dataset {kw or 'default'} failed: {type(e).__name__}")
        if ds is None:
            raise SystemExit("Could not load ar_res_reviews. Provide your own file with --csv data.csv")
        df = ds.to_pandas()
        label_col = "polarity" if "polarity" in df.columns else "label"
        df = df.rename(columns={label_col: "label"})
    df = df[["text", "label"]].dropna()
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])].drop_duplicates("text")
    if args.max_samples:
        df = df.sample(min(args.max_samples, len(df)), random_state=42)
    return df.reset_index(drop=True)


df = load_data()
print("Samples:", len(df))
print(df["label"].value_counts())

train_df, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=42)

# ---------- 1) Baseline ----------
vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100_000)
Xtr, Xte = vec.fit_transform(train_df.text), vec.transform(test_df.text)
lr = LogisticRegression(max_iter=1000).fit(Xtr, train_df.label)
base_pred = lr.predict(Xte)
base_acc = accuracy_score(test_df.label, base_pred)
base_f1 = f1_score(test_df.label, base_pred, average="macro")
print(f"\n[Baseline] acc={base_acc:.4f}  macro-F1={base_f1:.4f}")

# ---------- 2) Fine-tune BERT ----------
tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tok(batch["text"], truncation=True, max_length=128)


def to_ds(d):
    return Dataset.from_pandas(d.reset_index(drop=True)).map(tokenize, batched=True)


tr_ds, va_ds, te_ds = to_ds(train_df), to_ds(val_df), to_ds(test_df)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2,
    id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1})


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")}


targs = TrainingArguments(
    output_dir="checkpoints", num_train_epochs=args.epochs,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    learning_rate=2e-5, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="f1",
    fp16=torch.cuda.is_available(), report_to="none", logging_steps=50)

trainer = Trainer(model=model, args=targs, train_dataset=tr_ds, eval_dataset=va_ds,
                  processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                  compute_metrics=compute_metrics)
trainer.train()

# ---------- 3) Evaluation ----------
out = trainer.predict(te_ds)
pred = np.argmax(out.predictions, axis=-1)
bert_acc = accuracy_score(test_df.label, pred)
bert_f1 = f1_score(test_df.label, pred, average="macro")
print(f"\n[BERT] acc={bert_acc:.4f}  macro-F1={bert_f1:.4f}")
print(classification_report(test_df.label, pred, target_names=LABELS))

cm = confusion_matrix(test_df.label, pred)
plt.figure(figsize=(4, 3.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix (BERT)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)

pd.DataFrame({"model": ["TF-IDF + LogReg", "CAMeLBERT"],
              "accuracy": [base_acc, bert_acc],
              "macro_f1": [base_f1, bert_f1]}).to_csv("results.csv", index=False)

# ---------- 4) Save ----------
trainer.save_model("model")
tok.save_pretrained("model")
print("\nSaved model to ./model  |  results.csv  |  confusion_matrix.png")
