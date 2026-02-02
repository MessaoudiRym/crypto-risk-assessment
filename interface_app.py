import streamlit as st
import json
import os
from main import main as pipeline_main 

st.set_page_config(
    page_title="Crypto Risk Assessment",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

CRYPTO_LIST = [
    {"name": "Bitcoin", "id": "bitcoin", "symbol": "BTC"},
    {"name": "Ethereum", "id": "ethereum", "symbol": "ETH"},
    {"name": "Solana", "id": "solana", "symbol": "SOL"},
    # Ajoute ici...
]

def display_crypto_overview(meta):
    st.subheader("À propos de la crypto")

    mapping = {
        "Symbole": "Symbole",
        "Prix actuel": "prix actuel",
        "Cap. Boursière": "capitalisation boursière totale",
        "Volume 24h": "volume d’échanges en 24h",
        "classement selon la capitalisation boursière": "classement selon la capitalisation boursière",
        "Prix Max Historique": "prix maximal historique",
        "Coins en circulation": "total de coins en circulation",
        "Var. du prix 24h": "variation du prix en 24h",
        "Plafond Maximal": "plafond maximal",
        "Prix Min Historique": "prix minimal historique",
        "Total pièces existantes": "total de pièces existantes"
    }

    cols = st.columns(4)

    with cols[0]:
        st.metric("Symbole", meta.get(mapping["Symbole"], "N/A"))
    with cols[1]:
        st.metric("Prix actuel", f"{meta.get(mapping['Prix actuel'], 0):,.2f} $")
    with cols[2]:
        st.metric("Cap. Boursière", f"{meta.get(mapping['Cap. Boursière'], 0):,} $")
    with cols[3]:
        st.metric("Volume 24h", f"{meta.get(mapping['Volume 24h'], 0):,} $")


    with cols[0]:
        st.metric("classement selon la capitalisation boursière", f"#{meta.get(mapping['classement selon la capitalisation boursière'], 'N/A')}")
    with cols[1]:
        st.metric("Prix Max Historique", f"{meta.get(mapping['Prix Max Historique'], 0):,.2f} $")
    with cols[2]:
        st.metric("Coins en circulation", f"{meta.get(mapping['Coins en circulation'], 0):,}")
    with cols[3]:
        var = meta.get(mapping['Var. du prix 24h'], 0)
        prix = meta.get(mapping['Prix actuel'], 1)
        st.metric(
            "Var. du prix 24h",
            f"{var:+,.2f} $",
            delta=f"{(var/prix)*100:.2f}%" if prix != 0 else "N/A"
        )


    with cols[0]:
        st.metric("Plafond Maximal", f"{meta.get(mapping['Plafond Maximal'], 0):,}")
    with cols[1]:
        st.metric("Prix Min Historique", f"{meta.get(mapping['Prix Min Historique'], 0):,.2f} $")
    with cols[2]:
        st.metric("Total pièces existantes", f"{meta.get(mapping['Total pièces existantes'], 0):,}")


def display_price_chart(crypto_id):
    img_path = f"visualization/{crypto_id}_hist_day.png"
    if os.path.exists(img_path):
        st.subheader("Prix historique (journalier)")
        st.image(img_path, use_container_width=True)

def display_volume_chart(crypto_id):
    img_path = f"visualization/{crypto_id}_hist_hour.png"
    if os.path.exists(img_path):
        st.subheader("Volume (horaire)")
        st.image(img_path, use_container_width=True)

def display_sentiment(crypto_id):
    img_path = f"visualization/sentiment_pie_{crypto_id}.png"
    if os.path.exists(img_path):
        st.subheader("Sentiment communautaire")
        st.image(img_path, use_container_width=True)

def display_risk_analysis(crypto_id):
    col1, col2 = st.columns(2)
    img_jauge = f"visualization/global_jauge_{crypto_id}.png"
    img_donut = f"visualization/risk_donuts_{crypto_id}.png"
    with col1:
        if os.path.exists(img_jauge):
            st.subheader("Score de risque global")
            st.image(img_jauge, use_container_width=True)
    with col2:
        if os.path.exists(img_donut):
            st.subheader("Détail par catégorie")
            st.image(img_donut, use_container_width=True)

def display_advice(crypto_id):
    advice_path = f"visualization/advice_{crypto_id}.json"
    if os.path.exists(advice_path):
        with open(advice_path) as f:
            advice = json.load(f)
        st.subheader("Conseil d'investissement")
        st.success(advice.get('llm_advice', 'Pas de conseil disponible'))

def download_report(crypto_id):
    pdf_path = f"visualization/rapport_{crypto_id}.pdf"
    if os.path.exists(pdf_path):
        with open(pdf_path, "rb") as pdf_file:
            st.download_button(
                label="Télécharger le rapport PDF",
                data=pdf_file,
                file_name=f"rapport_{crypto_id}.pdf",
                mime="application/pdf"
            )

def main():
    st.sidebar.title("Crypto Risk Assessment")
    st.sidebar.write("Analysez les risques d'investissement en crypto")
    crypto_names = [c["name"] for c in CRYPTO_LIST]
    selected_name = st.sidebar.selectbox("Sélectionnez la crypto", crypto_names)
    selected_crypto = next(c for c in CRYPTO_LIST if c["name"] == selected_name)
    crypto_id = selected_crypto["id"]
    symbol = selected_crypto["symbol"]

    st.sidebar.write(f"Symbole : {symbol}")
    st.sidebar.write(f"ID interne : {crypto_id}")

    # Run assessment
    if st.sidebar.button("Lancer l'analyse", type="primary"):
        with st.spinner(f"Analyse en cours pour {selected_name}..."):
            pipeline_main(crypto_id) 

            st.header(f"Rapport d'analyse : {selected_name}")
            meta_path = f"visualization/metadata_{crypto_id}.json"
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                display_crypto_overview(meta)
            else:
                st.warning("Aucune information disponible.")

        display_price_chart(crypto_id)
        display_volume_chart(crypto_id)
        display_sentiment(crypto_id)
        display_risk_analysis(crypto_id)
        display_advice(crypto_id)
        download_report(crypto_id)

        if st.button("Analyser une autre crypto"):
            st.experimental_rerun()

    else:
        st.title("Outil d’évaluation des risques liés aux cryptomonnaies")
        st.write("""
        ## Analyse des risques d'investissement en crypto
        Cet outil évalue les risques liés aux cryptomonnaies (marché, technologie, régulation, sécurité, sentiment…).
        
        **Instructions** :
        1. Choisissez une cryptomonnaie dans la barre latérale
        2. Cliquez sur "Lancer l'analyse"
        3. Consultez le rapport détaillé, téléchargez le PDF, recommencez !
        """)
        st.info("Sélectionnez une crypto et cliquez sur 'Lancer l'analyse'.")

if __name__ == "__main__":
    main()
