import os
import json

def extract_summaries(summary_path):
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for item in data:
        summary = item.get("summary", "").strip()
        if not summary or summary.startswith("[ERROR]") or "exceeded your current quota" in summary:
            continue
        results.append({"text": summary})
    return results

def extract_social_texts(social_path):
    with open(social_path, "r", encoding="utf-8") as f:
        posts = json.load(f)

    results = []
    for post in posts:
        # texte du post
        post_txt = post.get("cleaned_post_text", "").strip()
        if post_txt:
            results.append({"text": post_txt})

        # textes des commentaires
        for c in post.get("comments", []):
            comm_txt = c.get("cleaned_comment_text", "").strip()
            if comm_txt:
                results.append({"text": comm_txt})

    return results

def prepare_annotation_dataset(
    crypto_id: str,
    summary_dir: str = "data/summary",
    social_path: str = "data/processed/processed_social_cryptocurrency.json",
    output_path: str = "data/annotation/annotated.jsonl"
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    entries = []

    news_sum = os.path.join(summary_dir, f"summarized_news_{crypto_id}.json")
    if os.path.exists(news_sum):
        entries += extract_summaries(news_sum)

    reg_sum = os.path.join(summary_dir, f"summarized_regulatory_{crypto_id}.json")
    if os.path.exists(reg_sum):
        entries += extract_summaries(reg_sum)

    if os.path.exists(social_path):
        entries += extract_social_texts(social_path)

    with open(output_path, "w", encoding="utf-8") as out:
        for entry in entries:
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
