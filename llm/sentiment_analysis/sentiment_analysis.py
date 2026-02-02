import os, json
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def vader_sentiment_file(crypto_id: str):
    inp  = f"data/annotation/annotated_{crypto_id}.jsonl"
    outp = f"data/sentiment_analysis/sentiment_vader_{crypto_id}.jsonl"
    os.makedirs(os.path.dirname(outp), exist_ok=True)

    analyzer = SentimentIntensityAnalyzer()

    with open(inp, "r", encoding="utf-8") as fin, \
        open(outp, "w", encoding="utf-8") as fout:
        for line in fin:
            txt = json.loads(line).get("text", "")
            vs  = analyzer.polarity_scores(txt)
            score = vs["compound"]         
            label = (
                "Positive" if score >  0.05 else
                "Negative" if score < -0.05 else
                "Neutral"
            )
            fout.write(json.dumps({
                "text": txt,
                "score": score,
                "sentiment": label
            }, ensure_ascii=False) + "\n")

