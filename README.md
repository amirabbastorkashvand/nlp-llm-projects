# GPU Computing and Persian NLP

A practical notebook exploring GPU performance optimization with PyTorch and classical Natural Language Processing (NLP) techniques for Persian text.

The notebook was independently implemented and executed. It combines hands-on GPU benchmarking with Persian text preprocessing, feature extraction, and sentiment classification experiments.

## Part 1 — GPU Computing and PyTorch Performance

- CPU vs. GPU computation benchmarking
- CUDA asynchronous execution and accurate timing with `torch.cuda.synchronize()`
- Host-to-device data transfer overhead
- Synchronization costs and scalar extraction with `.item()`
- Batch-size effects on throughput
- GPU memory management and cache cleanup
- Float32, Float16, BFloat16, and mixed-precision experiments
- Runtime comparisons involving ANN, CNN, and GAN workloads

**Recorded environment:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB), PyTorch 2.14.1+cu126, CUDA available.

**Recorded benchmark examples:** approximately 14.8× GPU speedup over CPU for a 4096×4096 matrix multiplication; mixed precision reduced iteration time from 12.54 ms to about 7.37 ms in the recorded experiment. These measurements are hardware- and workload-specific.

## Part 2 — Persian NLP

- Persian text normalization and tokenization
- Bag of Words (BOW)
- Binary and relative-frequency representations
- TF-IDF implemented manually and with scikit-learn
- Vocabulary construction and data-leakage prevention
- Word n-grams: unigrams, bigrams, and trigrams
- Negation handling in Persian text
- Character n-grams
- Comparison of word-level and character-level features
- Logistic Regression for sentiment classification

### Dataset and results

The experiment uses a small synthetic, template-based dataset of 180 Persian sentences. On the recorded split, TF-IDF with unigrams and bigrams achieved 87.0% test accuracy. The trigram configuration reached 100% training accuracy and 83.3% test accuracy, suggesting overfitting.

**Important limitation:** these results are from a small synthetic dataset and should not be interpreted as expected performance on real-world Persian user reviews. The notebook emphasizes feature engineering and methodological experiments rather than production-grade sentiment analysis.

## Technologies

- Python
- PyTorch
- CUDA
- NumPy
- Matplotlib
- scikit-learn
- Persian text preprocessing and feature engineering
- Jupyter Notebook

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/amirabbastorkashvand/nlp-llm-projects.git
   cd nlp-llm-projects
   ```
2. Install the general dependencies:
   ```bash
   python -m pip install jupyter numpy matplotlib scikit-learn
   ```
3. Install a PyTorch build suitable for your OS and hardware using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).
4. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
5. Open `gpu_computing_and_persian_nlp.ipynb` and run the cells. CUDA benchmarks require a compatible NVIDIA GPU; the NLP section can run on CPU.

## Repository structure

```text
nlp-llm-projects/
├── README.md
└── gpu_computing_and_persian_nlp.ipynb
```
