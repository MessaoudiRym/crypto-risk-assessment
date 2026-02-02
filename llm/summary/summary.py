import os
import json
import time
import google.generativeai as genai
from config.api_keys import GEMINI_API_KEY

class LLMSummarizer:
    def __init__(self, model_name="gemini-1.5-flash", delay=1.0):
        if not GEMINI_API_KEY:
            raise ValueError("Gemini API key not configured")
        genai.configure(api_key=GEMINI_API_KEY)
        self.model = genai.GenerativeModel(model_name)
        self.delay = delay

    def summarize(self, text):
        prompt = (
            "Summarize the following cryptocurrency article in 3 to 5 concise sentences, "
            "focusing on the key event, actors involved, and potential market impact.\n\n"
            "Eliminate unnecessary details and keep the summary precise and impactful.\n"
            f"Text:\n{text}"
        )
        resp = self.model.generate_content(prompt)
        return resp.text.strip()


def generate_news_summary(
    crypto_id: str,
    input_dir="data/processed",
    output_dir="data/summary",
    delay: float = 1.0
):
    in_path = os.path.join(input_dir, f"processed_news_{crypto_id}.json")
    with open(in_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # collecte des textes
    newsapi = [art.get("cleaned_text","") for art in data.get("newsapi",[])]
    rapidapi = [art.get("cleaned_summary","") for art in data.get("rapidapi",[])]

    all_texts = [("newsapi", i, txt) for i, txt in enumerate(newsapi)] + \
                [("rapidapi", i, txt) for i, txt in enumerate(rapidapi)]

    summarizer = LLMSummarizer(delay=delay)
    results = []

    for source, idx, text in all_texts:
        if not text:
            summary = ""
        else:
            try:
                summary = summarizer.summarize(text)
            except Exception as e:
                summary = f"[ERROR] {e}"
        results.append({
            "source": source,
            "index": idx,
            "summary": summary
        })
        time.sleep(delay)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"summarized_news_{crypto_id}.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def generate_regulatory_summary(
    crypto_id: str,
    input_dir="data/processed",
    output_dir="data/summary",
    delay: float = 1.0
):
    in_path = os.path.join(input_dir, f"processed_regulatory_{crypto_id}.json")
    with open(in_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    texts = [rec.get("cleaned_text","") for rec in records]

    summarizer = LLMSummarizer(delay=delay)
    results = []

    for idx, text in enumerate(texts):
        if not text:
            summary = ""
        else:
            try:
                summary = summarizer.summarize(text)
            except Exception as e:
                summary = f"[ERROR] {e}"
        results.append({
            "index": idx,
            "summary": summary
        })
        time.sleep(delay)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"summarized_regulatory_{crypto_id}.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
