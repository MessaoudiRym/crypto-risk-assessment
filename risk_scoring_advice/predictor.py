from __future__ import annotations
from pathlib import Path
from typing import List, Dict
import json, joblib, numpy as np, torch
from collections import Counter, defaultdict
from transformers import AutoModel, AutoTokenizer, logging 
import google.generativeai as genai
from config.api_keys import GEMINI_API_KEY

logging.set_verbosity_error()

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-1.5-flash")

class RiskPredictor:

    LABEL_NAMES = ["Market Risk","Technology Risk","Regulatory Risk","Security Risk","Project Risk"]
    MODEL_NAMES = ["roberta-base","distilroberta-base","yiyanghkust/finbert-tone"]

    severity_weights: dict[str, float] = {"Market Risk": 0.7,"Technology Risk": 0.9,"Regulatory Risk": 0.6,
    "Security Risk": 1.0,"Project Risk": 0.5,}

    weights: dict[str, float] = {"Market Risk": 0.084,"Technology Risk": 0.061,"Regulatory Risk": 0.268,
    "Security Risk": 0.337,"Project Risk": 0.249}

    tau: float = 0.05

    def __init__(self, device: str | None = None) -> None:
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        package_dir = Path(__file__).resolve().parent
        out_dir = package_dir / "ensemble_model"

        model_path = out_dir / "sklearn_ovr_lr_oversampled.joblib"
        thr_path = out_dir / "thresholds.json"

        self.clf = joblib.load(model_path)

        with open(thr_path, encoding="utf-8") as fp:
            self.thresholds: dict[str, float] = json.load(fp)
            
        self.models: list[AutoModel] = [AutoModel.from_pretrained(n).eval() for n in self.MODEL_NAMES]
        self.tokenizers: list[AutoTokenizer] = [AutoTokenizer.from_pretrained(n) for n in self.MODEL_NAMES]
        
    @torch.inference_mode()
    def _embed_one(self, text: str) -> np.ndarray:
        parts = []
        for model, tok in zip(self.models, self.tokenizers):
            enc = tok(text, return_tensors="pt",truncation=True, padding=True, max_length=256)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state[:, 0, :].cpu().numpy()
            parts.append(out)
        return np.concatenate(parts, axis=1)
    
    @torch.inference_mode()
    def _embed_batch(self, texts: List[str], bs: int = 16) -> np.ndarray:
        """Embeddings pour un lot de textes (n, total_dim)."""
        all_parts: list[np.ndarray] = []
        for model, tok in zip(self.models, self.tokenizers):
            sub = []
            for i in range(0, len(texts), bs):
                enc = tok(texts[i:i+bs], return_tensors="pt",truncation=True, padding=True, max_length=256)
                enc = {k: v.to(self.device) for k, v in enc.items()}
                sub.append(model(**enc).last_hidden_state[:, 0, :].cpu().numpy())
            all_parts.append(np.vstack(sub))
        return np.concatenate(all_parts, axis=1)
    
    def predict(self, text: str) -> List[str]:
        """Risques “High” pour un unique texte."""
        proba = self.clf.predict_proba(self._embed_one(text))[0]
        return [
            lab for i, lab in enumerate(self.LABEL_NAMES)
            if proba[i] >= self.thresholds[lab]
        ]

    def predict_batch(self, texts: List[str]) -> List[List[str]]:
        prob = self.clf.predict_proba(self._embed_batch(texts))  # (n, 5)
        out: list[list[str]] = []
        for row in prob:
            out.append([
                lab for i, lab in enumerate(self.LABEL_NAMES)
                if row[i] >= self.thresholds[lab]
            ])
        return out
    
    def predict_and_score(self, text: str) -> dict[str, object]:

        X = self._embed_one(text)  
        proba = self.clf.predict_proba(X)[0]

        detected_indices = [
            i
            for i, lbl in enumerate(self.LABEL_NAMES)
            if proba[i] * self.weights[lbl] >= self.tau
        ]

        if not detected_indices:
            return {"detected": [], "per_risk_score": {}, "score": 0.0}

        sigmas: dict[str, float] = {}
        for i in detected_indices:
            lbl = self.LABEL_NAMES[i]
            sigma_i = float(proba[i] * self.severity_weights[lbl])  # en 0–1
            sigmas[lbl] = sigma_i

        w_sub = np.array([self.weights[self.LABEL_NAMES[i]] for i in detected_indices])
        s_sub = np.array([sigmas[self.LABEL_NAMES[i]]    for i in detected_indices])

        score = float((w_sub * s_sub).sum() / w_sub.sum() * 100)

        return {
            "detected":       [self.LABEL_NAMES[i] for i in detected_indices],
            "per_risk_score": sigmas,
            "score":          score,
        }

def predict_file(
    crypto_id: str,
    in_dir: str | Path = "data/annotation",
    out_dir: str | Path = "data/risk"
) -> dict:

    in_path = Path(in_dir) / f"annotated_{crypto_id}.jsonl"
    if not in_path.exists():
        in_path = in_path.with_suffix(".json")
    if not in_path.exists():
        raise FileNotFoundError(in_path)

    texts: list[str] = []
    if in_path.suffix.lower() == ".jsonl":
        with open(in_path, encoding="utf-8") as fp:
            for line in fp:
                obj = json.loads(line)
                texts.append(obj.get("text", ""))
    else:
        data = json.load(open(in_path, encoding="utf-8"))
        if isinstance(data, list):
            texts = [d.get("text","") for d in data]
        else:
            texts = data.get("texts", [])

    rp = RiskPredictor()
    batch_risks = rp.predict_batch(texts)

    per_text_list: list[dict[str, object]] = []
    for txt, detected_labels in zip(texts, batch_risks):
        info = rp.predict_and_score(txt)
        per_text_list.append({
            "text": txt,
            "risks": info["detected"],
            "per_risk_score": info["per_risk_score"],
            "score": info["score"],
        })

    counts = Counter(r for sub in batch_risks for r in sub)
    aggregated = {lab: int(counts.get(lab, 0)) for lab in rp.LABEL_NAMES}

    sum_scores = defaultdict(float)
    count_scores = defaultdict(int)

    for entry in per_text_list:
        for label, sigma in entry["per_risk_score"].items():
            sum_scores[label] += sigma
            count_scores[label] += 1

    avg_percent: dict[str, float] = {}
    for label, total_sigma in sum_scores.items():
        cnt = count_scores.get(label, 0)
        avg_percent[label] = (total_sigma / cnt * 100.0) if cnt > 0 else 0.0

    total_score = sum(entry["score"] for entry in per_text_list)

    n_texts = len(per_text_list)

    global_score = (total_score / n_texts) if n_texts > 0 else 0.0

    prompt = f"""
    You are a cryptocurrency investment advisor.
    First, answer in one word (exactly): “Investir”, “Ne pas investir”, or “Attendre”.
    
    Key risk metrics for the project:
    • Number of mentions per risk category (aggregated):
    {', '.join(f"{k}: {v}" for k, v in aggregated.items())}
    • Average severity percentage per category (avg_percent):
    {', '.join(f"{k}: {v:.1f}%" for k, v in avg_percent.items())}
    • Overall global risk score: {global_score:.1f}/100
    
    Based on these aggregated counts, severity percentages, and the global score,
    what investment advice would you give? Provide a 1–2 sentence recommendation.
    the advice should be in french.
    """

    response = model.generate_content(prompt)
    advice = response.text.strip()

    result = {
        "per_text":     per_text_list,
        "aggregated":   aggregated,
        "avg_percent":  avg_percent,
        "global_score": global_score,
        "llm_advice":   advice,
    }

    out_path = Path(out_dir) / f"predicted_risks_{crypto_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)

    return result