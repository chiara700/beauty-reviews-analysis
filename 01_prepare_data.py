"""
01_prepare_data.py
------------------
Passo 1 del progetto: caricamento, pulizia e bilanciamento delle recensioni
Amazon della categoria "All Beauty" (dataset Amazon Reviews 2023, McAuley Lab).

Cosa fa lo script:
  1. carica le recensioni e le informazioni sui prodotti (metadata);
  2. unisce le due tabelle per avere il titolo del prodotto accanto a ogni recensione;
  3. pulisce il testo (HTML, spazi, recensioni vuote, duplicate o troppo corte);
  4. trasforma le stelle in un'etichetta di sentiment (positivo / negativo);
  5. crea un campione BILANCIATO per tutta la categoria (baseline);
  6. crea un campione bilanciato solo per le CREME VISO (approfondimento);
  7. salva i risultati in data/processed/ come file CSV.

Uso:
  python 01_prepare_data.py
"""

import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Impostazioni (si possono cambiare qui senza toccare il resto del codice)
# ---------------------------------------------------------------------------
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

REVIEWS_FILE = RAW_DIR / "All_Beauty.jsonl.gz"        # recensioni
META_FILE = RAW_DIR / "meta_All_Beauty.jsonl.gz"      # informazioni sui prodotti

MIN_WORDS = 10            # recensioni più corte vengono scartate
SAMPLE_PER_CLASS = 5000   # quante recensioni positive e quante negative tenere
RANDOM_STATE = 42         # fissa la casualità: stesso campione a ogni esecuzione

# Parole chiave per riconoscere una crema viso dal titolo del prodotto
FACE_CREAM_PATTERN = re.compile(
    r"\b(face|facial)\s+(cream|moisturi[sz]er|lotion)\b"
    r"|\b(night|day)\s+cream\b"
    r"|\bface\s+moisturi[sz]ing\b",
    flags=re.IGNORECASE,
)
# Escludiamo i prodotti che non sono per il viso (es. "face and body cream")
NOT_FACE_PATTERN = re.compile(r"\b(body|hand|foot|feet)\b", flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Caricamento
# ---------------------------------------------------------------------------
def load_data():
    print("Carico le recensioni...")
    reviews = pd.read_json(REVIEWS_FILE, lines=True, compression="gzip")
    reviews = reviews[["rating", "title", "text", "parent_asin", "verified_purchase"]]
    reviews = reviews.rename(columns={"title": "review_title"})

    print("Carico le informazioni sui prodotti...")
    meta = pd.read_json(META_FILE, lines=True, compression="gzip")
    meta = meta[["parent_asin", "title"]].rename(columns={"title": "product_title"})
    meta = meta.drop_duplicates(subset="parent_asin")

    # 2. Unione: ogni recensione riceve il titolo del suo prodotto
    df = reviews.merge(meta, on="parent_asin", how="left")
    print(f"  Recensioni caricate: {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# 3. Pulizia del testo
# ---------------------------------------------------------------------------
def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)   # toglie tag HTML come <br />
    text = re.sub(r"\s+", " ", text)       # spazi multipli -> uno solo
    return text.strip()


def clean_data(df):
    print("Pulisco i dati...")
    df = df.copy()
    df["review_title"] = df["review_title"].fillna("").map(clean_text)
    df["text"] = df["text"].fillna("").map(clean_text)

    # Uniamo titolo e testo della recensione: il titolo spesso riassume l'opinione
    df["review"] = (df["review_title"] + ". " + df["text"]).str.strip(". ")

    before = len(df)
    df = df[df["text"] != ""]                        # recensioni vuote
    df = df.drop_duplicates(subset="review")         # recensioni duplicate
    df["n_words"] = df["review"].str.split().str.len()
    df = df[df["n_words"] >= MIN_WORDS]              # recensioni troppo corte
    print(f"  Rimosse {before - len(df):,} recensioni (vuote, duplicate o corte)")
    print(f"  Rimangono {len(df):,} recensioni")
    return df


# ---------------------------------------------------------------------------
# 4. Etichetta di sentiment
# ---------------------------------------------------------------------------
def add_sentiment(df):
    # 1-2 stelle = negativo, 4-5 stelle = positivo.
    # Le recensioni a 3 stelle sono ambigue: le escludiamo dalla baseline.
    df = df[df["rating"] != 3].copy()
    df["sentiment"] = (df["rating"] >= 4).map({True: "positive", False: "negative"})
    print("Distribuzione del sentiment (prima del bilanciamento):")
    print(df["sentiment"].value_counts().to_string())
    return df


# ---------------------------------------------------------------------------
# 5-6. Bilanciamento
# ---------------------------------------------------------------------------
def balance(df, n_per_class):
    # Prende lo stesso numero di recensioni per ogni classe. Se una classe ne ha
    # meno di n_per_class, usiamo il numero più piccolo disponibile.
    n = min(n_per_class, df["sentiment"].value_counts().min())
    parts = [
        group.sample(n=n, random_state=RANDOM_STATE)
        for _, group in df.groupby("sentiment")
    ]
    balanced = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE)
    return balanced.reset_index(drop=True)


def is_face_cream(title):
    title = str(title)
    return bool(FACE_CREAM_PATTERN.search(title)) and not NOT_FACE_PATTERN.search(title)


# ---------------------------------------------------------------------------
# Programma principale
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df = clean_data(df)
    df = add_sentiment(df)

    columns = ["review", "rating", "sentiment", "product_title", "parent_asin", "n_words"]

    # Baseline: tutta la categoria bellezza
    beauty = balance(df, SAMPLE_PER_CLASS)
    beauty[columns].to_csv(OUT_DIR / "beauty_balanced.csv", index=False)
    print(f"\nBaseline bellezza salvata: {len(beauty):,} recensioni")
    print(beauty["sentiment"].value_counts().to_string())

    # Approfondimento: solo creme viso
    face = df[df["product_title"].map(is_face_cream)]
    print(f"\nRecensioni di creme viso trovate: {len(face):,}")
    print(face["sentiment"].value_counts().to_string())
    face_balanced = balance(face, SAMPLE_PER_CLASS)
    face_balanced[columns].to_csv(OUT_DIR / "face_cream_balanced.csv", index=False)
    print(f"Campione creme viso salvato: {len(face_balanced):,} recensioni")

    if face_balanced["sentiment"].value_counts().min() < 300:
        print("ATTENZIONE: meno di 300 recensioni negative per le creme viso. "
              "Valutate di allargare le parole chiave in FACE_CREAM_PATTERN.")


if __name__ == "__main__":
    main()
