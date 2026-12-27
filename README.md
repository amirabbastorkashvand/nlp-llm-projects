# NLP, LLMs, GPU Computing & Persian Sentiment Analysis

A collection of hands-on projects exploring GPU performance with PyTorch and Natural Language Processing (NLP) for Persian text. The repository currently includes two independently implemented and executed notebooks.

## Projects

### 1. Persian Sentiment Analysis with LSTM and TF-IDF

**Notebook:** [persian_sentiment_analysis_lstm_tfidf.ipynb](persian_sentiment_analysis_lstm_tfidf.ipynb)

An end-to-end Persian sentiment classification project comparing a classical TF-IDF + Logistic Regression baseline with a bidirectional LSTM implemented in PyTorch.

**What it covers**
- Persian text cleaning and normalization
- Dataset filtering, duplicate removal, and stratified train/validation/test splitting
- TF-IDF feature extraction and Logistic Regression baseline
- PyTorch embeddings, padding, batching, and sequence modeling
- Bidirectional LSTM architecture, class-weighted loss, dropout, and gradient-based training
- Early stopping / best-checkpoint selection, threshold selection, and evaluation
- Error analysis, inference on new comments, and model serialization/reloading

**Recorded results**

| Model | Test accuracy | Test macro F1 | Training time |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 92.8% | 0.922 | ~0.1 s |
| Bidirectional LSTM | 97.3% | 0.971 | ~4 s |

The LSTM run recorded 97.3% test accuracy and 0.971 macro F1, compared with 92.8% and 0.922 for the TF-IDF baseline. These are results from the recorded split and run, not a guarantee of generalization.

**Dataset limitation:** The comments are synthetic and template-generated. They are not real, scraped, or officially sourced Digikala reviews. The `digikala_*` filenames are retained from the notebook workflow; they do not indicate that the dataset comes from Digikala.

**Saved artifacts**
- [Trained LSTM checkpoint](digikala_lstm.pth)
- [TF-IDF baseline artifact](digikala_baseline.pkl)

### 2. GPU Computing and Persian NLP

**Notebook:** [gpu_computing_and_persian_nlp.ipynb](gpu_computing_and_persian_nlp.ipynb)

A practical notebook combining GPU performance experiments with classical NLP techniques for Persian text.

**GPU and PyTorch topics**
- CPU vs. GPU computation benchmarking
- CUDA asynchronous execution and accurate timing with `torch.cuda.synchronize()`
- Host-to-device data transfer overhead and synchronization costs
- Scalar extraction with `.item()`, batch-size effects, and GPU memory management
- Float32, Float16, BFloat16, and mixed-precision experiments
- Runtime comparisons involving ANN, CNN, and GAN workloads

**Persian NLP topics**
- Persian text normalization and tokenization
- Bag of Words and TF-IDF
- Vocabulary construction and data-leakage prevention
- Word n-grams, negation handling, and character n-grams
- Logistic Regression for sentiment classification

**Recorded environment:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), PyTorch 2.14.1+cu126, CUDA available.

**Recorded benchmark examples:** approximately 14.8× GPU speedup over CPU for a 4096×4096 matrix multiplication; mixed precision reduced iteration time from 12.54 ms to about 7.37 ms. Measurements are hardware- and workload-specific.

The NLP experiment uses a synthetic, template-based dataset of 180 Persian sentences. TF-IDF with unigrams and bigrams achieved 87.0% test accuracy on the recorded split. The trigram configuration reached 100% training accuracy and 83.3% test accuracy, suggesting overfitting. These results should not be interpreted as expected performance on real-world Persian user reviews.

## Technologies

- Python, Jupyter Notebook
- PyTorch, Torchvision, CUDA
- NumPy, Matplotlib
- scikit-learn
- Persian text preprocessing and feature engineering
- TF-IDF, Logistic Regression, LSTM

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/amirabbastorkashvand/nlp-llm-projects.git
   cd nlp-llm-projects
   ```
2. Install common dependencies:
   ```bash
   python -m pip install jupyter numpy matplotlib scikit-learn
   ```
3. Install a PyTorch build suitable for your OS and hardware using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).
4. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
5. Open either notebook and run its cells. CUDA benchmarks require a compatible NVIDIA GPU; the NLP workflows can run on CPU, though training speed will differ.

The saved `.pth` and `.pkl` artifacts are provided for loading the trained models. Only load pickle files from sources you trust.

## Repository structure

```text
nlp-llm-projects/
├── README.md
├── gpu_computing_and_persian_nlp.ipynb
├── persian_sentiment_analysis_lstm_tfidf.ipynb
├── digikala_lstm.pth
└── digikala_baseline.pkl
```
