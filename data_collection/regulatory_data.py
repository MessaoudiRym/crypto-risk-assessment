import requests
import json
import pandas as pd
import trafilatura
from goose3 import Goose
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from config.api_keys import NEWS_API_KEY
import os

REGULATORY_KEYWORDS = [
    "regulation", "regulatory", "law", "policy", "ban", "directive",
    "SEC", "MiCA", "CBDC", "AMF", "compliance", "legal", "prohibition"
]

class RegulatoryDataCollector:
    def __init__(self, crypto_id: str, query="crypto regulation"):
        self.crypto_id = crypto_id
        self.query = query
        self.newsapi_key = NEWS_API_KEY
        self.keywords = REGULATORY_KEYWORDS

    def fetch_newsapi_articles(self):
        if not self.newsapi_key:
            print("Clé API NewsAPI non définie.")
            return pd.DataFrame()

        from_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        keywords_query = ' OR '.join(self.keywords)
        query = f"{self.query} AND {self.crypto_id} AND ({keywords_query})"

        url = (
            "https://newsapi.org/v2/everything?"
            f"q={query}&"
            f"from={from_date}&"
            "sortBy=publishedAt&"
            "language=en&"
            f"apiKey={self.newsapi_key}"
        )

        response = requests.get(url)
        if response.status_code != 200:
            print(f"Erreur API NewsAPI {response.status_code}: {response.text}")
            return pd.DataFrame()

        articles = response.json().get("articles", [])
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
        """Récupère le contenu complet des articles avec plusieurs méthodes."""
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

                # Si trafilatura échoue, on essaye goose3
                if not text or len(text.strip()) < 100:
                    g = Goose()
                    article = g.extract(raw_html=response.text)
                    text = article.cleaned_text

                # Si goose3 échoue aussi, on essaye BeautifulSoup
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
        """Collecte les articles et extrait leur contenu."""
        df = self.fetch_newsapi_articles()

        if df.empty:
            print("Aucun article trouvé.")
            return df

        df = self.clean_articles(df)

        df["content"] = df["url"].apply(self.extract_full_text)

        df = df[df["content"].str.strip().str.lower() != "non disponible"]
        df = df[df["content"].str.strip() != ""]
        df.reset_index(drop=True, inplace=True)

        return df

def fetch_regulatory_data(
    crypto_id: str,
    query: str = "crypto regulation",
    output_dir: str = "data/collected"
) -> None:
    collector = RegulatoryDataCollector(crypto_id=crypto_id, query=query)
    try:
        df = collector.collect()
    except Exception:
        df = pd.DataFrame()  

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"regulatory_data_{crypto_id}.json")

    records = df.to_dict(orient="records")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
