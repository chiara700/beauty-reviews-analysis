"""
02_sentiment_baseline.py
------------------------
Passo 2 del progetto: classificatore di sentiment (baseline).

Cosa fa lo script:
  1. carica il campione bilanciato creato dallo script 1;
  2. divide i dati in training (80%) e test (20%);
  3. trasforma il testo in numeri con TF-IDF;
  4. addestra una regressione logistica;
  5. misura i risultati sul test: accuratezza, precision, recall, matrice di confusione;
  6. mostra le parole più tipiche delle recensioni positive e negative;
  7. salva due grafici nella cartella results/;
  8. (facoltativo) demo: scrivi una recensione e il modello la classifica.

Uso:
  python 02_sentiment_baseline.py                 -> categoria bellezza (baseline)
  python 02_sentiment_baseline.py --data face     -> solo creme viso
  python 02_sentiment_baseline.py --demo          -> aggiunge la demo interattiva
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva i grafici su file senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split

DATA_FILES = {
    "beauty": Path("data/processed/beauty_balanced.csv"),
    "face": Path("data/processed/face_cream_balanced.csv"),
}
RESULTS_DIR = Path("results")
RANDOM_STATE = 42
TOP_N_WORDS = 15

# Stopword = parole comuni senza significato (the, and, is...).
# Teniamo però le negazioni: "not good" e "good" hanno sentiment opposto!
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "neither", "cannot"}
STOP_WORDS = list(ENGLISH_STOP_WORDS - NEGATIONS)


def parse_args():
    parser = argparse.ArgumentParser(description="Sentiment analysis baseline")
    parser.add_argument("--data", choices=DATA_FILES.keys(), default="beauty",
                        help="beauty = tutta la categoria, face = creme viso")
    parser.add_argument("--demo", action="store_true",
                        help="alla fine, prova il modello scrivendo una recensione")
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Caricamento
    df = pd.read_csv(DATA_FILES[args.data])
    print(f"Dataset: {args.data} ({len(df):,} recensioni)")

    # 2. Divisione training / test.
    # stratify mantiene la stessa proporzione positive/negative in entrambe le parti.
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["sentiment"],
    )
    print(f"Training: {len(X_train):,} recensioni  |  Test: {len(X_test):,} recensioni")

    # 3. TF-IDF: ogni recensione diventa un vettore di numeri.
    # Ogni parola pesa di più se è frequente nella recensione ma rara nelle altre.
    # ngram_range=(1, 2) considera anche le coppie di parole ("not good", "broke out").
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        min_df=3,            # ignora parole che compaiono in meno di 3 recensioni
        max_features=20000,  # tiene al massimo 20.000 parole/coppie
    )
    X_train_vec = vectorizer.fit_transform(X_train)  # impara il vocabolario SOLO dal training
    X_test_vec = vectorizer.transform(X_test)        # applica lo stesso vocabolario al test

    # 4. Regressione logistica: impara un peso per ogni parola.
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train_vec, y_train)

    # 5. Valutazione sul test (recensioni mai viste durante l'addestramento)
    y_pred = model.predict(X_test_vec)
    print(f"\nAccuratezza: {accuracy_score(y_test, y_pred):.1%}\n")
    print(classification_report(y_test, y_pred, digits=3))

    labels = ["negative", "positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Matrice di confusione (righe = vero, colonne = previsto):")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matrice di confusione ({args.data})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_matrix_{args.data}.png", dpi=150)
    plt.close(fig)

    # 6. Parole più indicative: i pesi più alti spingono verso "positive",
    # quelli più bassi (negativi) verso "negative".
    words = np.array(vectorizer.get_feature_names_out())
    weights = model.coef_[0]  # la classe "positive" è quella con peso positivo
    order = np.argsort(weights)
    top_neg = order[:TOP_N_WORDS]
    top_pos = order[-TOP_N_WORDS:][::-1]

    print(f"\nParole più tipiche delle recensioni NEGATIVE:")
    print(", ".join(words[top_neg]))
    print(f"\nParole più tipiche delle recensioni POSITIVE:")
    print(", ".join(words[top_pos]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(words[top_neg][::-1], -weights[top_neg][::-1], color="#c0392b")
    axes[0].set_title("Negative")
    axes[1].barh(words[top_pos][::-1], weights[top_pos][::-1], color="#27ae60")
    axes[1].set_title("Positive")
    for ax in axes:
        ax.set_xlabel("Peso nel modello")
    fig.suptitle(f"Parole più indicative del sentiment ({args.data})")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"top_words_{args.data}.png", dpi=150)
    plt.close(fig)
    print(f"\nGrafici salvati nella cartella {RESULTS_DIR}/")

    # 8. Demo interattiva
    if args.demo:
        print("\n--- DEMO --- Scrivi una recensione in inglese (Invio vuoto per uscire)")
        while True:
            text = input("> ").strip()
            if not text:
                break
            vec = vectorizer.transform([text])
            label = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0].max()
            print(f"   {label.upper()} (sicurezza {prob:.0%})")


if __name__ == "__main__":
    main()
