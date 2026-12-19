# COVID-19 Tweet Sentiment Analyzer

A Streamlit web app that classifies COVID-19 tweets (or any English text) as **Negative**, **Neutral**, or **Positive** using three models trained on the COVID-19 NLP Text Classification dataset:

- **Simple RNN** (baseline)
- **BiLSTM**
- **DistilBERT / BERT** (fine-tuned with Hugging Face Transformers)

## Features

- Text area to enter a tweet or any text
- Dropdown to choose the model
- **Predict** button
- Predicted sentiment, confidence score, and the probability of every class (bar chart + table)
- The dropdown only lists models whose files exist in `saved_models/`

## Dataset

COVID-19 NLP Text Classification (`Corona_NLP_train.csv`, loaded with `encoding="ISO-8859-1"`).

- `OriginalTweet` is used as `Text` and `Sentiment` as `Label`
- The 5 original classes are simplified to 3: Extremely Negative / Negative -> **Negative**, Neutral -> **Neutral**, Positive / Extremely Positive -> **Positive**
- The `Irrelevant` class, missing values and duplicates are removed

The dataset is not included in this repository.

## Text Processing

### Simple RNN and BiLSTM

The app applies the same preprocessing used during training (`preprocess_text` in `app.py`):

1. Lowercase
2. Remove URLs, HTML tags, HTML entities and user mentions
3. Convert emojis to text
4. Expand contractions
5. Remove the `#` symbol but keep the word
6. Remove numbers and punctuation
7. Remove extra spaces
8. Tokenize (NLTK)
9. Remove stopwords, **keeping the negations** `not`, `no`, `nor`, `never`
10. Lemmatize (WordNet)

Then: Keras tokenizer -> padding -> model prediction.

Sequence settings (`saved_models/sequence_config.json`):

| Setting | Value |
|---|---|
| `max_len` | 60 |
| `vocab_size` | 20000 |
| `padding` | pre |
| `truncating` | post |

### DistilBERT / BERT

The tweet is only lightly cleaned (URLs, HTML tags, mentions and `#` removed), then passed to the transformer tokenizer (max length 128) and the fine-tuned model.

> TF-IDF is **not** used for the RNN, LSTM, or BERT models, and it is not used anywhere in this app.

## Project Structure

```
.
├── NLP_Sentiment_Analysis.ipynb
├── app.py                  # Streamlit application
├── requirements.txt        # Python dependencies
├── README.md
└── saved_models/
    ├── label_encoder.pkl
    ├── sequence_config.json
    ├── keras_tokenizer.pkl         # required for RNN / BiLSTM
    ├── lstm_model.keras            # BiLSTM model
    ├── rnn_model.keras             # Simple RNN model
    └── bert_sentiment_model/       # fine-tuned DistilBERT / BERT
        ├── config.json
        ├── model.safetensors 
        ├── tokenizer.json
        ├── tokenizer_config.json
        └── training_args.bin
```

Only `label_encoder.pkl` and `sequence_config.json` are currently in this repository. The trained models and the Keras tokenizer are produced by the training notebook and must be placed in `saved_models/` for the corresponding model to appear in the app.

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

The NLTK resources (`stopwords`, `wordnet`, `omw-1.4`, `punkt`, `punkt_tab`) are downloaded automatically the first time the app runs.

## Run the App

```bash
streamlit run app.py
```

Make sure the `saved_models/` folder is next to `app.py`. If no models are found, the app shows an error asking you to run the notebook first.

## Requirements

```
streamlit
tensorflow
transformers
torch
numpy
pandas
scikit-learn
nltk
emoji
contractions
matplotlib
seaborn
accelerate
```