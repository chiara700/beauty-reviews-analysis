#!/bin/bash
# ------------------------------------------------------------------
# run_project.command
# Esegue tutto il progetto con un doppio clic (Mac).
#   1. attiva l'ambiente Anaconda "beauty-reviews"
#   2. prepara i dati (script 1), solo se non sono già pronti
#   3. sentiment analysis su bellezza e creme viso (script 2)
#   4. topic modeling sulle recensioni negative (script 3)
#
# Per rifare anche la preparazione dei dati:
#   bash run_project.command --rifai-dati
# ------------------------------------------------------------------

# Ferma tutto al primo errore
set -e

# Lavora sempre nella cartella in cui si trova questo file
cd "$(dirname "$0")"

pausa() { echo; read -r -p "Premi Invio per chiudere la finestra..."; }
trap 'echo; echo "ERRORE: qualcosa non ha funzionato (vedi sopra)."; pausa' ERR

echo "=== Progetto Python: recensioni Amazon bellezza ==="
echo

# --- 1. Attivazione dell'ambiente Anaconda ---
if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
else
    CONDA_BASE="/opt/anaconda3"
fi
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate beauty-reviews
echo "Ambiente attivo: $CONDA_DEFAULT_ENV"
echo

# --- Controllo dei file del dataset ---
for f in data/raw/All_Beauty.jsonl.gz data/raw/meta_All_Beauty.jsonl.gz; do
    if [ ! -f "$f" ]; then
        echo "Manca il file $f"
        echo "Scaricalo da https://amazon-reviews-2023.github.io (riga All_Beauty)."
        false
    fi
done

# --- 2. Preparazione dei dati (script 1) ---
if [ "$1" == "--rifai-dati" ] || [ ! -f data/processed/beauty_balanced.csv ] \
   || [ ! -f data/processed/face_cream_balanced.csv ]; then
    echo "### Script 1: preparazione dei dati"
    python 01_prepare_data.py
else
    echo "### Script 1: dati già pronti in data/processed/, salto questo passaggio"
fi
echo

# --- 3. Sentiment analysis (script 2) ---
echo "### Script 2: sentiment, categoria bellezza"
python 02_sentiment_baseline.py
echo
echo "### Script 2: sentiment, creme viso"
python 02_sentiment_baseline.py --data face
echo

echo "### Script 3: topic modeling, categoria bellezza"
python 03_topic_modeling.py
echo
echo "### Script 3: topic modeling, creme viso"
python 03_topic_modeling.py --data face
echo

echo "=== Finito! I grafici sono nella cartella results/ ==="
pausa
