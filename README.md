# NLP Lab 13–14: Using Pre-Trained Transformers / Build-a-Transformer

IMDb sentiment classification (positive / negative):

- **Part A** — fine-tuning `bert-base-uncased` (Hugging Face Transformers, PyTorch).
- **Part B** — a simplified encoder-only Transformer built from scratch in PyTorch: `PositionalEncoding`, `ScaledDotProductAttention`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `SimpleTransformerClassifier`.
- **Part C** — experiments: sinusoidal vs learnable positions, number of heads (1/2/4/8), regularization (dropout, weight decay), cosine vs linear scheduler.

## Files

| File | Description |
|---|---|
| `NLP_lab13_14.ipynb` | full code with outputs |
| `requirements.txt` | dependencies |
| `result_lab13/summary.csv` | test metrics for every model |
| `result_lab13/history.csv` | loss / accuracy per epoch |
| `result_lab13/config_A.json`, `config_B.json` | hyperparameters |
| `result_lab13/*.png` | plots |

## How to run

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook NLP_lab13_14.ipynb   # Kernel -> Restart & Run All
```

Or without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace NLP_lab13_14.ipynb
```

The IMDb dataset (`stanfordnlp/imdb`) and `google-bert/bert-base-uncased` are downloaded automatically on the first run. On CPU the whole notebook takes about an hour; with a GPU it is several times faster. Dataset sizes are set in the first cell of section 1 (`N_TRAIN_A`, `N_TRAIN_B`, `N_TRAIN_C`, `N_VAL`, `N_TEST`). The random seed is fixed (`SEED = 42`).
