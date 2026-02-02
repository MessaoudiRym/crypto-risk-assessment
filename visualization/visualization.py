import os
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle, FancyArrow
import math

def load_market_data(crypto_id: str, data_dir: str = "data/collected") -> dict:

    file_path = Path(data_dir) / f"market_data_{crypto_id}.json"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} introuvable.")
    
    with open(file_path, "r", encoding="utf-8") as fp:
        raw = json.load(fp)
    
    if crypto_id not in raw:
        raise KeyError(f"Clé '{crypto_id}' manquante dans {file_path}.")
    
    return raw[crypto_id]

def extract_metadata(market: dict) -> dict:

    md = {}
    md["Cryptomonnaie sélectionnée"] = market.get("crypto_selected", "")
    md["Symbole"] = market.get("crypto_symbol", "")
    cg = market.get("coingecko_data", {})
    mapping = {
        "market_cap_rank": "classement selon la capitalisation boursière",
        "current_price": "prix actuel",
        "market_cap": "capitalisation boursière totale",
        "total_volume": "volume d’échanges en 24h",
        "circulating_supply": "total de coins en circulation",
        "total_supply": "total de pièces existantes",
        "max_supply": "plafond maximal",
        "ath": "prix maximal historique",
        "atl": "prix minimal historique",
        "price_change_24h": "variation du prix en 24h"
    }
    for key, display in mapping.items():
        md[display] = cg.get(key, None)
    return md

def plot_historical_series(series: list[dict], time_key: str, value_key: str,
                        title: str, output_path: Path):

    dates, values = [], []
    for entry in series:
        date_str = entry.get(time_key)
        if not date_str:
            continue
        try:
            dt = datetime.fromisoformat(date_str)
        except ValueError:
            dt = datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
        dates.append(dt)
        values.append(entry.get(value_key, None))
    if not dates or not values:
        return
    
    plt.figure(figsize=(10, 5))
    plt.plot(dates, values, marker='o', linewidth=1)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(value_key.capitalize())
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_exchange_volumes(exchanges: list[dict], output_path: Path):

    data = [
        (e.get("MARKET", ""), e.get("PRICE", 0))
        for e in exchanges
        if e.get("MARKET") and e.get("PRICE") is not None
    ]
    if not data:
        return

    data.sort(key=lambda x: x[1])
    markets, prices = zip(*data)

    height = max(4, len(markets) * 0.3)
    plt.figure(figsize=(8, height))
    
    bars = plt.barh(markets, prices, color="skyblue")
    plt.title("Prix par exchange")
    plt.xlabel("Prix (USD)")
    plt.ylabel("Exchange")
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar, price in zip(bars, prices):
        w = bar.get_width()
        plt.text(
            w + max(prices) * 0.005,  
            bar.get_y() + bar.get_height() / 2,
            f"{price:,.2f}", 
            va="center",
            fontsize=9
        )
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def visualize_market_data(crypto_id: str):

    market = load_market_data(crypto_id)

    metadata = extract_metadata(market)

    vis_dir = Path("visualization")
    vis_dir.mkdir(exist_ok=True)

    meta_path = vis_dir / f"metadata_{crypto_id}.json"
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    hist_day = market.get("historical_day", {}).get("Data", {}).get("Data", [])
    plot_historical_series(
        hist_day,
        time_key="date",
        value_key="close",
        title=f"{crypto_id} – Prix quotidien (30 derniers jours)",
        output_path=vis_dir / f"{crypto_id}_hist_day.png"
    )

    hist_hour = market.get("historical_hour", {}).get("Data", {}).get("Data", [])
    plot_historical_series(
        hist_hour,
        time_key="date",
        value_key="close",
        title=f"{crypto_id} – Prix horaire (24 dernières heures)",
        output_path=vis_dir / f"{crypto_id}_hist_hour.png"
    )

    hist_min = market.get("historical_minute", {}).get("Data", {}).get("Data", [])
    plot_historical_series(
        hist_min,
        time_key="date",
        value_key="close",
        title=f"{crypto_id} – Prix par minute (60 dernières minutes)",
        output_path=vis_dir / f"{crypto_id}_hist_minute.png"
    )

    exchanges = market.get("exchange_volumes", {}).get("Data", {}).get("Exchanges", [])
    plot_exchange_volumes(
        exchanges,
        output_path=vis_dir / f"{crypto_id}_exchange_prices.png"
    )

    return {
        "metadata_json": str(meta_path.resolve()),
        "chart_hist_day": str((vis_dir / f"{crypto_id}_hist_day.png").resolve()),
        "chart_hist_hour": str((vis_dir / f"{crypto_id}_hist_hour.png").resolve()),
        "chart_hist_minute": str((vis_dir / f"{crypto_id}_hist_minute.png").resolve()),
        "chart_exchange_prices": str((vis_dir / f"{crypto_id}_exchange_prices.png").resolve())
    }

def plot_sentiment(
    crypto_id: str,
    sentiment_dir: str = "data/sentiment_analysis",
    output_dir: str = "visualization"
) -> str | None:

    in_path = Path(sentiment_dir) / f"sentiment_vader_{crypto_id}.jsonl"
    if not in_path.exists():
        return None

    counts = {"Positive": 0, "Negative": 0, "Neutral": 0}
    total = 0
    with open(in_path, "r", encoding="utf-8") as fp:
        for line in fp:
            obj = json.loads(line)
            lbl = obj.get("sentiment", "")
            if lbl in counts:
                counts[lbl] += 1
                total += 1

    if total == 0:
        return None

    labels_en = ["Positive", "Negative", "Neutral"]
    french_labels = {
        "Positive": "Positif",
        "Negative": "Négatif",
        "Neutral": "Neutre"
    }
    sizes = [counts[l] / total * 100.0 for l in labels_en]
    labels_fr = [french_labels[l] for l in labels_en]

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels_fr,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#1E7FCB", "#74D0F1", "#A9EAFE"],  
        textprops={"fontsize": 12}
    )
    ax.axis("equal") 

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"sentiment_pie_{crypto_id}.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    return str(out_path.resolve())

def plot_risk_donuts(
    crypto_id: str,
    risk_dir: str = "data/risk",
    output_dir: str = "visualization"
) -> str | None:

    in_path = Path(risk_dir) / f"predicted_risks_{crypto_id}.json"
    if not in_path.exists():
        return None

    data = json.loads(open(in_path, "r", encoding="utf-8").read())
    avg_percent: dict[str, float] = data.get("avg_percent", {})
    if not avg_percent:
        return None

    name_map = {
        "Regulatory Risk": "Risque réglementaire",
        "Security Risk":    "Risque de sécurité",
        "Project Risk":     "Risque du projet",
        "Market Risk":      "Risque du marché",
        "Technology Risk":  "Risque technologique"
    }

    ordered_keys = [
        "Regulatory Risk",
        "Security Risk",
        "Project Risk",
        "Market Risk",
        "Technology Risk"
    ]

    fig, axes = plt.subplots(
        nrows=1, ncols=5,
        figsize=(20, 4),
        subplot_kw={"aspect": "equal"}
    )
    plt.subplots_adjust(wspace=0.3)

    for ax, key in zip(axes, ordered_keys):
        pct = avg_percent.get(key, 0.0)
        pct_clamped = max(0.0, min(100.0, pct))
        pct_clamped = round(pct_clamped, 2)

        data_vals = [pct_clamped, 100.0 - pct_clamped]
        colors = ["#1f77b4", "#dddddd"]  

        wedges, _ = ax.pie(
            data_vals,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"width": 0.25, "edgecolor": "white"}
        )

        ax.text(
            0, 0,
            f"{pct_clamped:.2f}%",
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold"
        )

        ax.set_title(name_map.get(key, key), fontsize=12, pad=15)
        ax.axis("equal")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"risk_donuts_{crypto_id}.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    return str(out_path.resolve())

def plot_global_gauge(
    crypto_id: str,
    risk_dir: str = "data/risk",
    output_dir: str = "visualization"
) -> str | None:

    in_path = Path(risk_dir) / f"predicted_risks_{crypto_id}.json"
    if not in_path.exists():
        return None

    data = json.loads(open(in_path, "r", encoding="utf-8").read())
    raw_score = data.get("global_score", None)
    if raw_score is None:
        return None

    score_pct = float(raw_score)
    score_pct = max(0.0, min(100.0, score_pct))
    score_pct = round(score_pct, 2)

    fig_width = 8
    fig_height = 4
    radius = 1.0
    inner_radius = 0.8
    center_x, center_y = 0, 0

    angle_score = 180 - (score_pct / 100.0) * 180

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height),
        subplot_kw={"aspect": "equal"}
    )
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.2, 1.2)
    ax.axis("off")

    wedge_blue = Wedge(
        center=(center_x, center_y),
        r=radius,
        theta1=angle_score,
        theta2=180,
        width=radius - inner_radius,
        facecolor="#3498db",
        edgecolor="none"
    )
    ax.add_patch(wedge_blue)

    wedge_gray = Wedge(
        center=(center_x, center_y),
        r=radius,
        theta1=0,
        theta2=angle_score,
        width=radius - inner_radius,
        facecolor="#dddddd",
        edgecolor="none"
    )
    ax.add_patch(wedge_gray)

    contour = Wedge(
        center=(center_x, center_y),
        r=radius,
        theta1=0,
        theta2=180,
        width=radius - inner_radius,
        facecolor="none",
        edgecolor="#bbbbbb",
        linewidth=2
    )
    ax.add_patch(contour)
    
    arrow_length = inner_radius * 0.9
    theta_rad = math.radians(angle_score)
    x_end = arrow_length * math.cos(theta_rad)
    y_end = arrow_length * math.sin(theta_rad)

    arrow = FancyArrow(
        center_x, center_y,
        x_end, y_end,
        width=0.04,
        head_width=0.12,
        head_length=0.12,
        length_includes_head=True,
        color="black"
    )
    ax.add_patch(arrow)

    center_dot = Circle((center_x, center_y), 0.06, color="black")
    ax.add_patch(center_dot)

    ax.text(
        0, -0.25, f"{score_pct:.2f} %",
        ha="center", va="center",
        fontsize=24, fontweight="bold", color="black"
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"global_jauge_{crypto_id}.png"
    plt.savefig(out_path, bbox_inches="tight", dpi=100)
    plt.close()
    return str(out_path.resolve())

def save_llm_advice(
    crypto_id: str,
    risk_dir: str = "data/risk",
    output_dir: str = "visualization"
) -> str | None:

    in_path = Path(risk_dir) / f"predicted_risks_{crypto_id}.json"
    if not in_path.exists():
        return None

    data = json.loads(open(in_path, "r", encoding="utf-8").read())
    advice = data.get("llm_advice", None)
    if advice is None:
        return None

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"advice_{crypto_id}.json"

    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump({"llm_advice": advice}, fp, ensure_ascii=False, indent=2)

    return str(out_path.resolve())

def visualize_all(crypto_id: str):

    results_market = visualize_market_data(crypto_id)

    result_pie = plot_sentiment(crypto_id)

    result_donuts = plot_risk_donuts(crypto_id)

    result_gauge = plot_global_gauge(crypto_id)
    
    result_advice = save_llm_advice(crypto_id)

    return {
        "market": results_market,
        "sentiment_pie": result_pie,
        "risk_donuts": result_donuts,
        "global_gauge": result_gauge,
        "llm_advice": result_advice
    }