from __future__ import annotations

# ────────────────────────── IMPORTS ────────────────────────────
import json
import random
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from skmultilearn.model_selection import iterative_train_test_split
from torch import nn
from torch.utils.data import WeightedRandomSampler
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

_old_np_array = np.array
def _patched_array(*args, **kwargs):
    kwargs.pop("copy", None)
    return _old_np_array(*args, **kwargs)
np.array = _patched_array                     


SEED = 42
LABEL_NAMES = ["Market Risk","Technology Risk","Regulatory Risk","Security Risk","Project Risk"]
N_LABELS = len(LABEL_NAMES)

# Arborescence
REPO_ROOT = Path(__file__).resolve().parents[1]          
DATA_DIR  = REPO_ROOT / "data" / "annotation"
RAW_PATH  = DATA_DIR / "annotated_risks.jsonl"

OUT_DIR   = REPO_ROOT / "risk_scoring_advice" / "ensemble_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    warnings.filterwarnings("ignore", category=UserWarning)
set_seed()


rows = [json.loads(l) for l in open(RAW_PATH, encoding="utf-8")]

cleaned, seen = [], set()
for o in rows:
    txt   = o.get("text", "").strip()
    lbls  = [l.title().strip() for l in o.get("detected_risks", []) if l]
    lbls  = [l for l in lbls if l in LABEL_NAMES]
    if txt and lbls and txt not in seen:
        cleaned.append({"text": txt, "detected_risks": lbls})
        seen.add(txt)


Y_full = MultiLabelBinarizer(classes=LABEL_NAMES).fit_transform([r["detected_risks"] for r in cleaned])
X_full = np.arange(len(cleaned)).reshape(-1, 1)

X_tr, Y_tr, X_tmp, Y_tmp = iterative_train_test_split(X_full, Y_full, test_size=0.2)
X_val, Y_val, X_te, Y_te = iterative_train_test_split(X_tmp, Y_tmp, test_size=0.5)

train_rows = [cleaned[i[0]] for i in X_tr]
valid_rows = [cleaned[i[0]] for i in X_val]
test_rows  = [cleaned[i[0]] for i in X_te]


mlb = MultiLabelBinarizer(classes=LABEL_NAMES)
Y_train = mlb.fit_transform([r["detected_risks"] for r in train_rows])
Y_valid = mlb.transform([r["detected_risks"] for r in valid_rows])
Y_test  = mlb.transform([r["detected_risks"] for r in test_rows])

for rows, mat in zip([train_rows, valid_rows, test_rows],[Y_train,   Y_valid,   Y_test]):
    for r, y in zip(rows, mat):
        r["labels"] = y.astype(float).tolist()


model_names = ["roberta-base","distilroberta-base","yiyanghkust/finbert-tone"]
tokenizers = {n: AutoTokenizer.from_pretrained(n) for n in model_names}

ds_splits = {}
for split, rows in [("train", train_rows),("valid", valid_rows),("test",  test_rows)]:
    ds = Dataset.from_list(rows)
    ds = ds.map(
        lambda b, name=model_names[0]: tokenizers[name](
            b["text"], truncation=True, padding="max_length", max_length=256
        ),
        batched=True, remove_columns=["text", "detected_risks"]
    )
    ds_splits[split] = ds
ds  = DatasetDict(ds_splits)
nds = ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])        

# SAMPLER 

class_weights = (len(train_rows) - Y_train.sum(axis=0)) / (Y_train.sum(axis=0) + 1e-6)
rare_mask     = Y_train.sum(axis=0) < 3
repeat_factor = np.where(rare_mask, 10, 1)

sample_weights = [((class_weights * y).sum()/y.sum()) * ((repeat_factor * y).sum()/y.sum()) for y in Y_train]
train_sampler = WeightedRandomSampler(sample_weights,len(sample_weights),replacement=True)

pos_weight = torch.tensor(class_weights, dtype=torch.float)
gamma_vec  = torch.tensor([1.5, 3.0, 1.5, 1.5, 3.0])

class FocalLoss(nn.Module):
    def __init__(self, pos_weight, gamma_vec):
        super().__init__()
        self.bce   = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
        self.gamma = gamma_vec
    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        return (((1-p)**self.gamma) * self.bce(logits, targets)).mean()

#  MLP HEAD POUR LES MODELS HF 

class MLPHead(nn.Module):
    def __init__(self, hidden_size, num_labels):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(hidden_size, num_labels)
        )
    def forward(self, x): return self.classifier(x)


def build_model(name: str):
    m = AutoModelForSequenceClassification.from_pretrained(
        name,
        problem_type="multi_label_classification",
        num_labels=N_LABELS,
        ignore_mismatched_sizes=True,
    )
    m.classifier = MLPHead(m.config.hidden_size, N_LABELS)
    return m

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = logits.cpu().numpy() if isinstance(logits, torch.Tensor) else logits
    labels = labels.cpu().numpy() if isinstance(labels, torch.Tensor) else labels
    labels = labels.astype(int)
    probs  = torch.sigmoid(torch.tensor(logits)).numpy()
    preds  = (probs >= 0.5).astype(int)
    return {
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_micro": f1_score(labels, preds, average="micro", zero_division=0),
    }
    
# EMBEDDINGS + LOGREG OVERSAMPLÉE 

models = {n: AutoModel.from_pretrained(n).eval() for n in model_names}
tokenizers = {name: AutoTokenizer.from_pretrained(name) for name in model_names}

# Fonction d’extraction [CLS]
def embed_texts(texts: list[str], model, tokenizer, batch_size: int = 16) -> np.ndarray:
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc   = tokenizer(batch, return_tensors="pt",truncation=True, padding=True, max_length=256)
        with torch.no_grad():
            out = model(**enc)
        cls = out.last_hidden_state[:, 0, :].cpu().numpy()
        embs.append(cls)
    return np.vstack(embs)

# Embeddings concaténés
texts_train, texts_valid, texts_test = (
    [r["text"] for r in train_rows],
    [r["text"] for r in valid_rows],
    [r["text"] for r in test_rows],
)

X_train_parts, X_valid_parts, X_test_parts = [], [], []
for n in model_names:
    X_train_parts.append(embed_texts(texts_train, models[n], tokenizers[n]))
    X_valid_parts.append(embed_texts(texts_valid, models[n], tokenizers[n]))
    X_test_parts .append(embed_texts(texts_test,  models[n], tokenizers[n]))

X_tr  = np.concatenate(X_train_parts, axis=1)
X_val = np.concatenate(X_valid_parts, axis=1)
X_te  = np.concatenate(X_test_parts,  axis=1)

# Oversampling Technology Risk

tech_idx   = LABEL_NAMES.index("Technology Risk")
tech_rows  = np.where(Y_train[:, tech_idx] == 1)[0]

X_tr_aug   = np.concatenate([X_tr] + [X_tr[tech_rows]] * 10, axis=0)
Y_train_aug= np.concatenate([Y_train] + [Y_train[tech_rows]] * 10, axis=0)

# Entraînement LogReg OvR

clf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
clf.fit(X_tr_aug, Y_train_aug)

# Calibration des seuils sur validation

probs_val  = clf.predict_proba(X_val)
thresholds = {}
for k, lbl in enumerate(LABEL_NAMES):
    p, r, t     = precision_recall_curve(Y_valid[:,k], probs_val[:,k])
    f1          = 2*p*r/(p+r+1e-9)
    thresholds[lbl] = float(t[f1.argmax()])
thresholds["Technology Risk"] = min(0.30, thresholds["Technology Risk"])

#  Sauvegarde des artefacts

joblib.dump(clf, OUT_DIR / "sklearn_ovr_lr_oversampled.joblib")
json.dump(thresholds, open(OUT_DIR / "thresholds.json", "w"))

# ÉVALUATION FINALE 

probs_test = clf.predict_proba(X_te)
preds      = np.zeros_like(probs_test, dtype=int)
for i, lbl in enumerate(LABEL_NAMES):
    preds[:,i] = (probs_test[:,i] >= thresholds[lbl]).astype(int)

report = classification_report(
    Y_test,
    preds,
    target_names=LABEL_NAMES,
    zero_division=0,
)

report_path = OUT_DIR / "classification_report.txt"
with open(report_path, "w", encoding="utf-8") as fp:
    fp.write(report + "\n")

#  VISUALISATION 

from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

actual_counts    = Y_test.sum(axis=0)
predicted_counts = preds.sum(axis=0)

precisions = precision_score(Y_test, preds, average=None, zero_division=0)
recalls    = recall_score(   Y_test, preds, average=None, zero_division=0)
f1s        = f1_score(       Y_test, preds, average=None, zero_division=0)

x, width = np.arange(len(LABEL_NAMES)), 0.25
fig, ax  = plt.subplots(figsize=(10, 6))
ax.bar(x - width, actual_counts,    width, label="Vraies occurrences")
ax.bar(x,         predicted_counts, width, label="Prédictions positives")
ax.bar(x + width, f1s * actual_counts, width, label="F1 × support")

ax.set_xticks(x)
ax.set_xticklabels(LABEL_NAMES, rotation=45, ha="right")
ax.set_ylabel("Nombre / F1×support")
ax.set_title(" Données Actuelles vs Prédites  • F1 par classe")
ax.grid(axis="y", linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()

plot_path = OUT_DIR / "metrics_barplot.png"
fig.savefig(plot_path, dpi=300)
plt.close(fig) 

df_metrics = pd.DataFrame({
    "Classe":    LABEL_NAMES,
    "Support":   actual_counts,
    "Précision": precisions,
    "Rappel":    recalls,
    "F1-score":  f1s,
})

table_path = OUT_DIR / "metrics_table.txt"
with open(table_path, "w", encoding="utf-8") as fp:
    fp.write(df_metrics.to_markdown(index=False, floatfmt=".2f") + "\n")
