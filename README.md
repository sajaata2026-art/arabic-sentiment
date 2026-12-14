# Arabic Sentiment Analysis

A project for classifying Arabic restaurant reviews as **positive** or **negative**. It compares a TF-IDF + Logistic Regression baseline with a fine-tuned **CAMeLBERT** model.

## Project files

- `train.py` — loads the dataset, trains/evaluates both models, and saves the fine-tuned model and evaluation outputs.
- `app.py` — launches a Gradio interface using a locally saved model.
- `requirements.txt` — Python dependencies.

## Dataset

The training script loads `hadyelsahar/ar_res_reviews` from Hugging Face Datasets. The script expects text and binary sentiment labels (`0` = negative, `1` = positive). The dataset's usage/license terms should be checked with its publisher before redistribution or commercial use; a clearly stated license was not confirmed during preparation. Dataset reference: ElSahar & El-Beltagy (2015).

## Setup

Python 3.10 or newer is recommended. A CUDA-enabled GPU is recommended for fine-tuning; CPU training may be very slow.

```bash
pip install -r requirements.txt
```

## Train

Quick smoke test (small sample and one epoch):

```bash
python train.py --max_samples 2000 --epochs 1
```

Full training (default: all available data, three epochs):

```bash
python train.py
```

After successful training, the script creates:

- `model/` — fine-tuned model and tokenizer (not included in this GitHub upload).
- `results.csv` — baseline and CAMeLBERT evaluation metrics.
- `confusion_matrix.png` — confusion matrix for the test split.

## Run the demo

Run training first so that the `model/` directory exists, then launch:

```bash
python app.py
```

The Gradio app opens a local web interface for Arabic text classification.

## Results

No evaluation metrics are included yet. Add the measured values from `results.csv` here after training; do not report unmeasured scores.

## Next steps

- Add error analysis for dialect, sarcasm, and ambiguous reviews.
- Evaluate on additional Arabic dialects and datasets.
- Optionally publish the trained model and a hosted Gradio demo separately.
