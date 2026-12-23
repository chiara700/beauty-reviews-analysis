# Di cosa si lamentano i clienti insoddisfatti della bellezza?
### Sentiment analysis e topic modeling delle recensioni Amazon di prodotti di bellezza

Progetto Python per il corso di **Data Mining and Text Analytics** (A.A. 2026-2027),
Laurea Magistrale in *Artificial Intelligence for Business and Society*, Università IULM.

## Domanda di ricerca

> Quali sono i principali motivi di insoddisfazione dei clienti nei prodotti di bellezza
> su Amazon, e sono diversi per le creme viso?

Rispondiamo in due passi:

1. **Sentiment analysis** – un classificatore che distingue le recensioni positive da quelle negative.
2. **Topic modeling** – LDA sulle recensioni negative, per scoprire *di cosa* si lamentano i clienti.

Entrambi i passi sono eseguiti su tutta la categoria bellezza (baseline) e solo sulle creme viso (approfondimento).

## Dataset

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io) del McAuley Lab (UC San Diego),
categoria **All_Beauty**: circa 700.000 recensioni e le informazioni di circa 112.000 prodotti.

Il dataset **non è incluso** nel repository perché è troppo grande. Per scaricarlo:

1. Andare su https://amazon-reviews-2023.github.io
2. Nella riga *All_Beauty*, cliccare su **review** e su **meta**.
3. Mettere i due file in `data/raw/` **senza scompattarli**:
   - `data/raw/All_Beauty.jsonl.gz`
   - `data/raw/meta_All_Beauty.jsonl.gz`

## Struttura del progetto

```
beauty-reviews-analysis/
├── 01_prepare_data.py        # Passo 1: caricamento, pulizia e bilanciamento dei dati
├── 02_sentiment_baseline.py  # Passo 2: classificatore di sentiment (TF-IDF + regressione logistica)
├── 03_topic_modeling.py      # Passo 3: topic modeling LDA sulle recensioni negative
├── environment.yml           # Ambiente Anaconda
├── run_project.command       # Facoltativo: esegue tutti i passi con un doppio clic (macOS)
├── data/
│   ├── raw/                  # dataset scaricato (non su GitHub)
│   └── processed/            # campioni bilanciati creati dal passo 1
└── results/                  # grafici e file CSV creati dai passi 2 e 3
```

## Come iniziare

### Prerequisiti

[Anaconda](https://www.anaconda.com/download) installato sul computer.

### Installazione

1. Clonare il repository:
   ```bash
   git clone https://github.com/chiara700/beauty-reviews-analysis.git
   cd beauty-reviews-analysis
   ```
2. Creare l'ambiente Anaconda (solo la prima volta):
   ```bash
   conda create -n beauty-reviews python=3.11 pandas scikit-learn matplotlib -y
   ```
   oppure, in modo equivalente, `conda env create -f environment.yml`
3. Attivarlo (ogni volta che si apre un nuovo Terminale):
   ```bash
   conda activate beauty-reviews
   ```
4. Scaricare il dataset come spiegato sopra.

### Utilizzo

```bash
python 01_prepare_data.py                    # prepara i dati (qualche minuto)
python 02_sentiment_baseline.py              # sentiment, tutta la categoria bellezza
python 02_sentiment_baseline.py --data face  # sentiment, solo creme viso
python 02_sentiment_baseline.py --demo       # scrivi una recensione e il modello ne indica il sentiment
python 03_topic_modeling.py                  # temi delle recensioni negative, bellezza (6 temi)
python 03_topic_modeling.py --data face      # temi delle recensioni negative, creme viso (3 temi)
```

## Metodo

**Passo 1 – Preparazione dei dati** (`01_prepare_data.py`)
- Le recensioni vengono unite ai titoli dei prodotti; si tolgono HTML, duplicati e recensioni sotto le 10 parole.
- Le stelle diventano etichette: 1-2 stelle = *negativa*, 4-5 stelle = *positiva*.
  Le recensioni a 3 stelle sono escluse perché ambigue.
- Le recensioni positive sono 3 volte più numerose delle negative, quindi creiamo **campioni bilanciati**
  (stesso numero di positive e negative); altrimenti il modello imparerebbe a dire quasi sempre "positiva".
- Le creme viso sono riconosciute da parole chiave nel titolo del prodotto (*face cream, facial moisturizer,
  night cream, day cream*…).

**Passo 2 – Sentiment analysis** (`02_sentiment_baseline.py`)
- 80% dei dati per l'addestramento, 20% per il test su recensioni mai viste.
- **TF-IDF** con parole singole e coppie di parole (es. *"not good"*). Si tolgono le parole comuni,
  ma si **tengono le negazioni** (*not, no, never*), perché invertono il sentiment.
- La **regressione logistica** impara un peso per ogni parola; i pesi più alti mostrano le parole
  più tipiche delle recensioni positive e negative.

**Passo 3 – Topic modeling** (`03_topic_modeling.py`)
- Solo recensioni negative; le parole vengono contate con **CountVectorizer**.
- Qui si tolgono anche le negazioni e le parole generiche (*product, work, disappointed*…), perché
  sappiamo già che le recensioni sono negative e vogliamo sapere *di cosa* parlano.
  L'elenco delle parole generiche è stato raffinato dopo un primo risultato.
- **LDA** (Latent Dirichlet Allocation) raggruppa in temi le parole che compaiono spesso insieme;
  leggendo le parole principali e le recensioni di esempio diamo un nome a ogni tema.

## Risultati

### Sentiment analysis

| | Bellezza (baseline) | Creme viso |
|---|---|---|
| Recensioni dopo la pulizia | 550.802 | 2.935 |
| Campione bilanciato | 10.000 | 896 |
| Recensioni di test | 2.000 | 180 |
| **Accuratezza** | **91,5%** | **92,8%** |

Gli errori sono equilibrati tra le due classi. La differenza tra le due accuratezze non è significativa,
perché il test delle creme viso contiene solo 180 recensioni.

### Temi delle recensioni negative

| Bellezza (6 temi) | Peso | | Creme viso (3 temi) | Peso |
|---|---|---|---|---|
| Effetto deludente su pelle e occhi | 19% | | **Effetto negativo sulla pelle** | **39%** |
| Non vale i soldi: qualità e taglia | 19% | | Non vale il prezzo / odore sgradevole | 32% |
| Prodotti per capelli e parrucche | 18% | | Uso, confezione e ingredienti | 29% |
| Odore e confezione | 16% | | | |
| Diverso dalla foto o dalla descrizione | 14% | | | |
| Si rompe / scadente | 13% | | | |

Grafici: `results/confusion_matrix_*.png`, `results/top_words_*.png`, `results/topics_*.png`.

### Conclusione

Le lamentele su **prezzo, odore e confezione** sono comuni a tutta la categoria bellezza.
Per le **creme viso** il motivo principale di insoddisfazione (quasi 4 recensioni negative su 10) è che
il prodotto **non mantiene la promessa sulla pelle**: la secca, la irrita o non è adatto al tipo di pelle.
Per un brand di creme viso la priorità è la coerenza tra ciò che il prodotto promette e il suo effetto reale.

### Limiti

- La categoria All_Beauty contiene prodotti molto diversi, quindi alcuni temi raggruppano le recensioni
  per *tipo di prodotto* (capelli, unghie) invece che per *tipo di lamentela*.
- Per le creme viso ci sono solo 448 recensioni negative: i temi sono meno stabili, quindi abbiamo scelto
  3 temi, più facili da interpretare di 4.
- Le stelle sono usate come etichetta di sentiment, ma in alcune recensioni testo e stelle non coincidono.

## Licenza

Il progetto è distribuito con licenza MIT – vedi [LICENSE](LICENSE).

## Ringraziamenti

Vedi [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).
