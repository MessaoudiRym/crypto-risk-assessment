from pathlib import Path
import traceback

from data_collection.market_data       import fetch_market_data
from data_collection.news_data         import fetch_news_data
from data_collection.regulatory_data   import fetch_regulatory_data
from data_collection.social_media_data import fetch_social_media_data
from data_preprocessing.text_processor import run_preprocessing
from llm.summary.summary import (
    generate_news_summary,
    generate_regulatory_summary
)
from annotation_risk.prepare_texts_for_annotation import prepare_annotation_dataset
from llm.sentiment_analysis.sentiment_analysis import vader_sentiment_file
from risk_scoring_advice.predictor import predict_file
from visualization.visualization import visualize_all


def step_collect(crypto: str):
    try:
        fetch_market_data(crypto)
    except Exception:
        traceback.print_exc()
    
    try:
        fetch_news_data(query=crypto)
    except Exception:
        traceback.print_exc()
    
    try:
        fetch_regulatory_data(crypto_id=crypto)
    except Exception:
        traceback.print_exc()
    
    try:
        fetch_social_media_data()
    except Exception:
        traceback.print_exc()

def step_preprocessing(crypto: str):
    try:
        run_preprocessing(crypto_id=crypto)
    except Exception:
        traceback.print_exc()

def step_summary(crypto: str):
    try:
        generate_news_summary(crypto)
        generate_regulatory_summary(crypto)
    except Exception:
        traceback.print_exc()

def step_annotation(crypto: str):
    try:
        prepare_annotation_dataset(
            crypto_id=crypto,
            output_path=f"data/annotation/annotated_{crypto}.jsonl"
        )
    except Exception:
        traceback.print_exc()
        
def step_sentiment(crypto: str):
    try:
        vader_sentiment_file(crypto)
    except Exception:
        traceback.print_exc()

def step_risk(crypto: str):
    try:
        predict_file(crypto)
    except Exception:
        traceback.print_exc()

def step_visualization(crypto: str):
    try:
        visualize_all(crypto)
    except Exception:
        traceback.print_exc()

def main(crypto_id: str):  
    step_collect(crypto_id)
    step_preprocessing(crypto_id)
    step_summary(crypto_id)
    step_annotation(crypto_id)
    step_sentiment(crypto_id)  
    step_risk(crypto_id) 
    step_visualization(crypto_id) 
    