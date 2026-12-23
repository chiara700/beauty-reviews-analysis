"""
03_topic_modeling.py
--------------------
Passo 3 del progetto: topic modeling sulle recensioni NEGATIVE.

Domanda: di cosa si lamentano i clienti?

Cosa fa lo script:
  1. carica il campione bilanciato e tiene solo le recensioni negative;
  2. conta le parole di ogni recensione (CountVectorizer), togliendo
     le parole comuni e quelle che non aiutano a capire il tema;
  3. applica LDA (Latent Dirichlet Allocation), che raggruppa le parole
     che compaiono spesso insieme in "temi";
  4. stampa le parole principali di ogni tema;
  5. assegna a ogni recensione il suo tema principale e calcola il peso di ogni tema;
  6. mostra 2 recensioni di esempio per tema;
  7. salva un grafico e un file CSV nella cartella results/.

Uso:
  python 03_topic_modeling.py                          -> bellezza, 6 temi
  python 03_topic_modeling.py --data face              -> creme viso, 3 temi
  python 03_topic_modeling.py --data face --topics 5   -> scegli tu il numero di temi
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

DATA_FILES = {
    "beauty": Path("data/processed/beauty_balanced.csv"),
    "face": Path("data/processed/face_cream_balanced.csv"),
}
DEFAULT_TOPICS = {"beauty": 6, "face": 3}  # meno recensioni -> meno temi (con 4 il tema 3 era confuso)
RESULTS_DIR = Path("results")
RANDOM_STATE = 42
TOP_N_WORDS = 10

# Qui, a differenza dello script 2, togliamo anche le negazioni:
# "not" compare in quasi tutte le recensioni negative e non dice DI COSA si parla.
# Aggiungiamo parole molto frequenti nelle recensioni che non indicano un tema.
EXTRA_STOP_WORDS = {
    "product", "products", "item", "items", "buy", "bought", "purchase", "purchased",
    "amazon", "use", "used", "using", "would", "one", "get", "got", "really", "also",
    "even", "like", "just", "time", "thing", "things", "way", "make", "made",
    "don", "didn", "doesn", "isn", "wasn", "won", "ve", "ll", "star", "stars",
    # Aggiunte dopo il primo risultato: parole generiche presenti in quasi tutti i temi
    "work", "works", "worked", "working", "does", "did", "good", "great", "better",
    "disappointed", "tried", "try", "came", "think", "wouldn",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS)

# Per le creme viso togliamo anche le parole che descrivono il prodotto stesso:
# compaiono in tutti i temi e non aiutano a distinguerli.
FACE_STOP_WORDS = {"face", "facial", "cream", "creams", "moisturizer", "moisturizers"}


def parse_args():
    parser = argparse.ArgumentParser(description="Topic modeling sulle recensioni negative")
    parser.add_argument("--data", choices=DATA_FILES.keys(), default="beauty",
                        help="beauty = tutta la categoria, face = creme viso")
    parser.add_argument("--topics", type=int, default=None,
                        help="numero di temi (default: 6 per beauty, 3 per face)")
    return parser.parse_args()


def main():
    args = parse_args()
    n_topics = args.topics or DEFAULT_TOPICS[args.data]
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Solo recensioni negative
    df = pd.read_csv(DATA_FILES[args.data])
    neg = df[df["sentiment"] == "negative"].reset_index(drop=True)
    print(f"Dataset: {args.data}  |  recensioni negative: {len(neg):,}  |  temi: {n_topics}")

    # 2. Conteggio delle parole.
    # LDA lavora sui conteggi (quante volte compare ogni parola), non su TF-IDF.
    stop_words = STOP_WORDS + list(FACE_STOP_WORDS) if args.data == "face" else STOP_WORDS
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",  # solo parole di almeno 3 lettere
        min_df=5,     # ignora parole presenti in meno di 5 recensioni
        max_df=0.5,   # ignora parole presenti in più di metà delle recensioni
    )
    X = vectorizer.fit_transform(neg["review"])
    words = np.array(vectorizer.get_feature_names_out())
    print(f"Vocabolario: {len(words):,} parole")

    # 3. LDA: ogni tema è un insieme di parole, ogni recensione è un mix di temi.
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="batch",
        max_iter=20,
        random_state=RANDOM_STATE,
    )
    doc_topics = lda.fit_transform(X)  # per ogni recensione: quanto appartiene a ogni tema

    # 5. Tema principale di ogni recensione e peso dei temi
    neg["topic"] = doc_topics.argmax(axis=1) + 1          # temi numerati da 1
    neg["topic_score"] = doc_topics.max(axis=1)
    shares = neg["topic"].value_counts(normalize=True).sort_index()

    # 4 + 6. Parole principali ed esempi per ogni tema
    labels = []
    for t in range(n_topics):
        top_words = words[np.argsort(lda.components_[t])[::-1][:TOP_N_WORDS]]
        labels.append(", ".join(top_words[:4]))
        share = shares.get(t + 1, 0)
        print(f"\n=== TEMA {t + 1}  ({share:.0%} delle recensioni negative) ===")
        print("Parole: " + ", ".join(top_words))

        examples = (neg[neg["topic"] == t + 1]
                    .sort_values("topic_score", ascending=False)
                    .head(2)["review"])
        for text in examples:
            short = textwrap.shorten(text, width=200, placeholder="...")
            print(textwrap.indent(textwrap.fill(f"- {short}", width=90), "   "))

    # 7. Grafico del peso dei temi
    fig, ax = plt.subplots(figsize=(9, 0.6 * n_topics + 1.5))
    y_labels = [f"Tema {t + 1}: {labels[t]}" for t in range(n_topics)]
    values = [shares.get(t + 1, 0) * 100 for t in range(n_topics)]
    ax.barh(y_labels[::-1], values[::-1], color="#c0392b")
    ax.set_xlabel("% delle recensioni negative")
    ax.set_title(f"Temi delle recensioni negative ({args.data})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"topics_{args.data}.png", dpi=150)
    plt.close(fig)

    # CSV: ogni recensione negativa con il suo tema, per controllare a mano
    neg[["review", "rating", "product_title", "topic", "topic_score"]].to_csv(
        RESULTS_DIR / f"topics_{args.data}.csv", index=False)

    print(f"\nSalvati in {RESULTS_DIR}/: topics_{args.data}.png e topics_{args.data}.csv")
    print("Ora dai un nome a ogni tema leggendo le parole e gli esempi!")


if __name__ == "__main__":
    main()
