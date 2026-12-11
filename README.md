# Cranfield Information Retrieval System

An Information Retrieval System implemented in Python using the Cranfield dataset.

This project explores two document retrieval approaches based on TF-IDF weighting and cosine similarity.

## Features

- Cranfield dataset loading and preprocessing
- Inverted index construction
- Term Frequency (TF) and Inverse Document Frequency (IDF) calculation
- TF-IDF document weighting
- Document vector length calculation
- Fast Cosine Score retrieval using a heap-based Top-K selection
- IDF threshold-based candidate document filtering
- Evaluation using Precision@10 and Mean Average Precision (MAP)
- Precision-Recall curve visualization

## Retrieval Methods

### Question 1: Standard Retrieval

The system builds an inverted index and uses TF-IDF weights to retrieve the most relevant documents for each query.

### Question 2: Threshold-Based Retrieval

The system filters query terms using an IDF threshold (τ). Only documents containing at least one retained query term are considered as candidate documents. Cosine similarity is then calculated for this candidate set.

## Evaluation Results

The system evaluates the first 10 queries using Precision@10 and MAP.

| Metric | Question 1 | Question 2 |
|---|---:|---:|
| MAP | 0.3217 | 0.3038 |
| Mean Precision@10 | 0.27 | 0.27 |

For the first query, the threshold-based method reduces the candidate set from 1,400 documents to 398 documents using τ = 2.0.

## Project Structure

```text
cranfield-information-retrieval/
├── evaluation.py
├── index.py
├── main.py
├── preprocessing.py
├── retrieval.py
├── weighting.py
├── precision_recall.png
├── precision_recall_q2.png
├── README.md
└── LICENSE
```

## Requirements

- Python 3
- ir_datasets
- matplotlib
- numpy

## Installation

Clone the repository:

```bash
git clone https://github.com/GhazalRezaei8387/cranfield-information-retrieval.git
cd cranfield-information-retrieval
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install ir_datasets matplotlib numpy
```

## Usage

Run the main program:

```bash
python main.py
```

The program evaluates both retrieval methods and generates Precision-Recall plots.

## Visualizations

### Question 1: Standard Retrieval

![Precision-Recall Curve - Question 1](precision_recall.png)

### Question 2: Threshold-Based Retrieval

![Precision-Recall Curve - Question 2](precision_recall_q2.png)

## Dataset

The project uses the Cranfield collection through the `ir_datasets` library.

## License

This project is licensed under the MIT License.
