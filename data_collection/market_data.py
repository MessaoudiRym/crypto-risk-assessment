import requests
from datetime import datetime, timezone
import json
import os
from config.api_keys import CRYPTOCOMPARE_API_KEY

class MarketDataCollector:
    def __init__(self):
        self.coingecko_base_url = "https://api.coingecko.com/api/v3"
        self.cryptocompare_base_url = "https://min-api.cryptocompare.com/data"
        self.api_key = CRYPTOCOMPARE_API_KEY

    def convert_timestamp(self, timestamp):
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')

    def get_crypto_details(self, crypto_id):
        url = f"{self.coingecko_base_url}/coins/{crypto_id}"
        response = requests.get(url)
        
        if response.status_code == 200:
            coin_data = response.json()
            metrics = {
                "symbol": coin_data["symbol"],
                "market_cap_rank": coin_data["market_cap_rank"],
                "current_price": coin_data["market_data"]["current_price"]["usd"],
                "market_cap": coin_data["market_data"]["market_cap"]["usd"],
                "total_volume": coin_data["market_data"]["total_volume"]["usd"],
                "circulating_supply": coin_data["market_data"]["circulating_supply"],
                "total_supply": coin_data["market_data"]["total_supply"],
                "max_supply": coin_data["market_data"]["max_supply"],
                "ath": coin_data["market_data"]["ath"]["usd"],
                "atl": coin_data["market_data"]["atl"]["usd"],
                "price_change_24h": coin_data["market_data"]["price_change_24h"],
                "categories": coin_data.get("categories", [])
            }
            return metrics
        return {}

    def get_historical_data(self, symbol, currency="USD", limit=30, timeframe="day"):
        endpoints = {
            "day": "/v2/histoday",
            "hour": "/v2/histohour",
            "minute": "/v2/histominute"
        }
        endpoint = endpoints.get(timeframe, "/v2/histoday")
        url = f"{self.cryptocompare_base_url}{endpoint}"
        params = {"fsym": symbol, "tsym": currency, "limit": limit, "api_key": self.api_key}
        response = requests.get(url, params=params)
        
        if response.status_code == 200:
            data = response.json()
            if "Data" in data and "Data" in data["Data"]:
                data["Data"]["TimeFrom"] = self.convert_timestamp(data["Data"]["TimeFrom"])
                data["Data"]["TimeTo"] = self.convert_timestamp(data["Data"]["TimeTo"])

                for entry in data["Data"]["Data"]:
                    entry["date"] = self.convert_timestamp(entry["time"])
                    del entry["time"]
            return data
        return {}

    def get_exchange_volumes(self, symbol):
        url = f"{self.cryptocompare_base_url}/top/exchanges/full"
        params = {"fsym": symbol, "tsym": "USD", "api_key": self.api_key}
        response = requests.get(url, params=params)
        return response.json() if response.status_code == 200 else {}

    def collect_market_data(self, crypto_id):
        crypto_data = self.get_crypto_details(crypto_id)
        crypto_symbol = crypto_data.get("symbol", crypto_id).upper()

        historical_day = self.get_historical_data(crypto_symbol, timeframe="day")
        historical_hour = self.get_historical_data(crypto_symbol, timeframe="hour")
        historical_minute = self.get_historical_data(crypto_symbol, timeframe="minute")
        exchange_volumes = self.get_exchange_volumes(crypto_symbol)

        return {
            "crypto_selected": crypto_id,
            "crypto_symbol": crypto_symbol,
            "coingecko_data": crypto_data,
            "historical_day": historical_day,
            "historical_hour": historical_hour,
            "historical_minute": historical_minute,
            "exchange_volumes": exchange_volumes
        }
        
def fetch_market_data(
    crypto_id: str,
    output_dir: str = "data/collected"
) -> None:
    
    collector = MarketDataCollector()
    try:
        data = collector.collect_market_data(crypto_id)
    except Exception:
        data = {}

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"market_data_{crypto_id}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({crypto_id: data}, f, ensure_ascii=False, indent=2)
