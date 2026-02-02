import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import json
import os
import emoji

class TextPreprocessor:
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')

        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')

        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""

        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) 
        text = re.sub(r'@\w+', '', text)  
        text = re.sub(r'#\w+', '', text)  
        text = re.sub(r'[^\w\s]', '', text)  
        text = text.lower()  
        text = re.sub(r'\s+', ' ', text).strip()
        text = text.replace("\n", " ")  
        text = emoji.replace_emoji(text, replace='')
        
        return text

    def tokenize_text(self, text):
        """Tokenise le texte en mots."""
        return word_tokenize(text)

    def lemmatize_tokens(self, tokens):
        """Lemmatise les tokens."""
        return [self.lemmatizer.lemmatize(word) for word in tokens]

    def preprocess_text(self, text):
        """Applique toutes les étapes de prétraitement au texte sans suppression des stop words."""
        cleaned_text = self.clean_text(text)
        tokens = self.tokenize_text(cleaned_text)
        lemmatized_tokens = self.lemmatize_tokens(tokens) 

        return {
            'cleaned_text': cleaned_text,
            'processed_text': ' '.join(lemmatized_tokens)  
        }

def run_preprocessing(
    crypto_id: str,
    output_dir: str = "data/processed"
) -> None:

    tp = TextPreprocessor()
    os.makedirs(output_dir, exist_ok=True)

    # 1. News data
    news_in = os.path.join("data", "collected", f"news_data_{crypto_id}.json")
    with open(news_in, 'r', encoding='utf-8') as f:
        news = json.load(f)

    # traiter newsapi
    for art in news.get("newsapi", []):
        proc = tp.preprocess_text(art.get("content", ""))
        art.update(proc)

    # traiter rapidapi
    for art in news.get("rapidapi", []):
        proc = tp.preprocess_text(art.get("summary", ""))
        art.update({
            'cleaned_summary': proc['cleaned_text'],
            'processed_summary': proc['processed_text']
        })

    news_out = os.path.join(output_dir, f"processed_news_{crypto_id}.json")
    with open(news_out, 'w', encoding='utf-8') as f:
        json.dump(news, f, ensure_ascii=False, indent=2)

    # 2. Regulatory data
    reg_in = os.path.join("data", "collected", f"regulatory_data_{crypto_id}.json")
    with open(reg_in, 'r', encoding='utf-8') as f:
        regs = json.load(f)

    for rec in regs:
        proc = tp.preprocess_text(rec.get("content", ""))
        rec.update(proc)

    reg_out = os.path.join(output_dir, f"processed_regulatory_{crypto_id}.json")
    with open(reg_out, 'w', encoding='utf-8') as f:
        json.dump(regs, f, ensure_ascii=False, indent=2)

    # 3. Social media data
    sm_in = os.path.join("data", "collected", f"social_media_data_cryptocurrency.json")
    with open(sm_in, 'r', encoding='utf-8') as f:
        posts = json.load(f)

    for post in posts:
        # ––––––– Prétraitement du texte du post –––––––
        raw_post = post.get("text", "")
        proc_post = tp.preprocess_text(raw_post)
        # Champs explicites pour le post
        post["cleaned_post_text"]   = proc_post["cleaned_text"]
        post["processed_post_text"] = proc_post["processed_text"]
        
        # ––––––– Prétraitement des commentaires –––––––
        for c in post.get("comments", []):
            raw_c = c.get("text", "")
            proc_c = tp.preprocess_text(raw_c)
            c["cleaned_comment_text"]   = proc_c["cleaned_text"]
            c["processed_comment_text"] = proc_c["processed_text"]

    sm_out = os.path.join(output_dir, "processed_social_cryptocurrency.json")
    with open(sm_out, 'w', encoding='utf-8') as f:
        json.dump(posts, f, ensure_ascii=False, indent=2)
