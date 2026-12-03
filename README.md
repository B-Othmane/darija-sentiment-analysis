# Darija Sentiment Analysis

**English** | [Français](README.fr.md)

Classify short school-related comments written in Latin-script Moroccan Darija as positive or negative. This is a solo academic project by **Othmane Bouhddar** at ISGA. It compares a linear model with a small neural network and includes a command-line demo.

## Try the demo

From the repository root, create a virtual environment and install the dependencies. The setup was tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python darija_sentiment.py --comment "prof kaychra7 mzyan" --comment "l cours khayb bzaf"
```

The command trains the three variants on the [fictional sample](examples/demo_comments.csv), compares them, and prints a predicted label for each comment using the best-scoring variant on that split. Sample scores are a smoke check only. The original coursework results below used a different dataset.

```text
'prof kaychra7 mzyan' -> positive
'l cours khayb bzaf' -> negative
```

To try your own authorized dataset, supply a UTF-8 CSV with a `text` column and a `label` column containing `positive` or `negative`.

```bash
python darija_sentiment.py --data /path/to/your-comments.csv --comment "tp 3awnni nfhem"
```

## Approach and original coursework results

1. Lowercase the comments and normalize punctuation and spacing while preserving the digits used in Latin-script Darija.
2. Make a stratified 80/20 train/test split. Fit TF-IDF on the training text only.
3. Compare logistic regression with word unigrams, logistic regression with word unigrams and bigrams, and a multilayer perceptron (MLP) with the same unigram and bigram features.

The [coursework notebook](notebooks/darija_sentiment.ipynb) uses the [original dataset](data/darijadata.csv) of 202 comments, split evenly between the two labels, with 41 held-out examples.

| Model | Accuracy on the coursework split |
| --- | ---: |
| TF-IDF + logistic regression (unigrams) | 73.2% |
| TF-IDF + logistic regression (unigrams and bigrams) | 75.6% |
| TF-IDF + MLP (unigrams and bigrams) | 65.9% |

The unigram-and-bigram logistic regression model was selected for the original interactive demo. Because the same small split was used to compare models, these numbers are exploratory. The preprocessing targets Latin-script Darija, and the dataset covers a narrow school-review domain.

Open the coursework notebook in Jupyter after installing the project dependencies. Run `python darija_sentiment.py --data data/darijadata.csv` to train with the same CSV from the command line. The CLI and notebook use different training settings. The notebook writes its fitted model files locally.
