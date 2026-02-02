import os
import requests
import pandas as pd
import json
import time
from datetime import datetime, timedelta
from config.api_keys import NEWS_API_KEY, RAPID_API_KEY
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from requests_html import HTMLSession
import trafilatura
from goose3 import Goose

class NewsDataCollector:
    def __init__(self, query="crypto"):
        self.query = query
        self.newsapi_key = NEWS_API_KEY
        self.rapidapi_key = RAPID_API_KEY
        self.rapidapi_host = "news-api65.p.rapidapi.com"
        self.rapidapi_base_url = (
            "https://news-api65.p.rapidapi.com/api/v1/crypto/articles?format=json&time_frame=24h&page=2&limit=100"
        )

    def fetch_newsapi_articles(self):
        if not self.newsapi_key:
            print("Clé API NewsAPI non définie.")
            return pd.DataFrame()

        url = (
            f"https://newsapi.org/v2/everything?"
            f"q={self.query}&"
            "language=en&"
            "sortBy=publishedAt&"
            "pageSize=50&"
            f"apiKey={self.newsapi_key}"
        )

        response = requests.get(url)
        data = response.json()

        if data.get("status") != "ok":
            print(f"Erreur API NewsAPI: {data.get('message', 'Erreur inconnue')}")
            return pd.DataFrame()

        articles = data.get("articles", [])
        return pd.DataFrame([{
            "source": a["source"]["name"],
            "title": a["title"],
            "url": a["url"],
            "published_at": a["publishedAt"]
        } for a in articles])
        
    def extract_with_bs4(self, response):
        """Extraction alternative avec BeautifulSoup."""
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        return "\n".join([p.get_text() for p in paragraphs]) if paragraphs else "Non disponible"
    
    def extract_full_text(self, url):
        headers = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 15_0 like Mac OS X)"
        }
    
        try:
            response = requests.get(url, headers=headers)
            if response.status_code == 403:
                print(f"Accès interdit (403) à {url}. Article ignoré.")
                return "Non disponible"
            if response.status_code == 401:
                print(f"Accès restreint (401) à {url}. Article ignoré.")
                return "Non disponible"

            if response.status_code == 200:
                text = trafilatura.extract(response.text)

                if not text or len(text.strip()) < 100:
                    g = Goose()
                    article = g.extract(raw_html=response.text)
                    text = article.cleaned_text

                if not text or len(text.strip()) < 100:
                    text = self.extract_with_bs4(response)

                return text if text else "Non disponible"

            else:
                print(f"Erreur HTTP {response.status_code} sur {url}")
                return "Non disponible"
        except Exception as e:
            print(f"Erreur sur {url}: {e}")
            return "Non disponible"
        
    def clean_articles(self, df):
        """Supprime les sources indésirables et les doublons dans le DataFrame."""

        bad_sources = ["biztoc", "yahoo entertainment", "google news", "cointelegraph", "cryptoslate", "yahoo"]

        df = df[~df["source"].str.lower().isin(bad_sources)]

        df = df.drop_duplicates(subset=["title", "url"], keep="first")

        df.reset_index(drop=True, inplace=True)

        return df
    
    def collect(self):
        """Collecte les articles et extrait leur contenu"""
        df = self.fetch_newsapi_articles()

        if df.empty:
            print("Aucun article trouvé.")
            return df

        # Nettoyage des sources indésirables et suppression des doublons
        df = self.clean_articles(df)

        # Extraction du texte
        df["content"] = df["url"].apply(self.extract_full_text)

        # Filtrer les articles vides ou non exploitables
        df = df[df["content"].str.strip().str.lower() != "non disponible"]
        df = df[df["content"].str.strip() != ""]
        df.reset_index(drop=True, inplace=True)

        return df

    def get_rapidapi_articles(self):
        try:
            headers = {
                "X-RapidAPI-Key": self.rapidapi_key,
                "X-RapidAPI-Host": self.rapidapi_host
            }

            response = requests.get(self.rapidapi_base_url, headers=headers, timeout=10)
        
            if response.status_code != 200:
                return []

            data = response.json()

            if not isinstance(data, dict) or "data" not in data or not isinstance(data["data"], list):
                return []

            articles_data = data["data"]
            articles = []
            for article in articles_data:
                articles.append({
                    "title": article.get("title"),
                    "summary": article.get("summary"),
                    "media": article.get("media", []),
                    "link": article.get("link"),
                    "authors": [a.get("name") for a in article.get("authors", [])],
                    "published": article.get("published"),
                    "category": article.get("category"),
                    "subCategory": article.get("subCategory"),
                    "language": article.get("language"),
                    "timeZone": article.get("timeZone"),
                    "sentiment": article.get("sentiment", {}).get("label", "neutral")
                })
            return articles

        except Exception as e:
            return []

def fetch_news_data(
    query: str = "crypto",
    output_dir: str = "data/collected"
) -> None:
    collector = NewsDataCollector(query=query)

    try:
        df_newsapi = collector.fetch_newsapi_articles()
        df_newsapi = collector.clean_articles(df_newsapi) if not df_newsapi.empty else df_newsapi
        df_newsapi["content"] = df_newsapi["url"].apply(collector.extract_full_text)
        # Garder uniquement les articles valides
        df_newsapi = df_newsapi[
            df_newsapi["content"].str.strip().astype(bool) &
            (df_newsapi["content"].str.lower() != "non disponible")
        ]
        newsapi_records = df_newsapi.to_dict(orient="records")
    except Exception:
        newsapi_records = []

    try:
        rapidapi_records = collector.get_rapidapi_articles()
    except Exception:
        rapidapi_records = []

    combined = {
        "newsapi": newsapi_records,
        "rapidapi": rapidapi_records
    }

    os.makedirs(output_dir, exist_ok=True)
    safe_query = query.replace(" ", "_").lower()
    output_path = os.path.join(output_dir, f"news_data_{safe_query}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)       