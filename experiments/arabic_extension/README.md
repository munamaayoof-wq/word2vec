# Arabic Word2Vec Extension – SANAD

## Project Overview

ITML601 – P8: Word Embeddings on a New Corpus
Tier 1 Extension

This extension investigates Arabic word embeddings
using the original Word2Vec C implementation and
the SANAD Arabic news corpus.

The study evaluates the effects of context window
size, vector dimensionality and negative sampling
on word embedding quality.

## Original Implementation

- Repository: https://github.com/tmikolov/word2vec
- Source commit: 20c129a
- Architecture: CBOW
- Training hardware: CPU
- Original C implementation retained without modification

## Dataset

The Arabic corpus was prepared using the AlKhaleej
subset of the SANAD dataset.

| Property | Value |
|---|---:|
| Original articles | 45,500 |
| Processed articles | 45,484 |
| Sampling fraction | 30% |
| Sampling method | Stratified random sampling |
| Sampling seed | 10 |
| Sampled articles | 13,645 |
| Training tokens | 4,870,715 |
| Unique corpus words | 220,071 |
| Minimum word count | 5 |
| Trained vocabulary size | 63,545 |

The sampling seed was verified by reconstructing
the saved sample and obtaining an exact match.

## Preprocessing

- Unicode NFKC normalization
- URL removal
- Arabic diacritic removal
- Tatweel removal
- Alef normalization
- Removal of non-Arabic characters
- Whitespace normalization
- Duplicate article removal
- Minimum article length filtering

Stop words were retained. Stemming and lemmatization
were not applied.

## Experimental Design

Seven CBOW models were trained using a
one-factor-at-a-time hyperparameter sweep.

| Experiment | Dimensions | Window | Negative samples |
|---|---:|---:|---:|
| E1 | 100 | 5 | 5 |
| E2 | 100 | 2 | 5 |
| E3 | 100 | 10 | 5 |
| E4 | 50 | 5 | 5 |
| E5 | 200 | 5 | 5 |
| E6 | 100 | 5 | 2 |
| E7 | 100 | 5 | 10 |

Fixed parameters:

- Iterations: 5
- Minimum count: 5
- Subsampling: 0.0001
- Hierarchical softmax: disabled
- CPU threads: 2
- Binary model output

## Evaluation Methodology

Two published Arabic evaluation benchmarks were used:

1. Arabic WordSim-353:
   cosine similarity and Spearman rank correlation.

2. Arabic analogy benchmark:
   normalized-vector 3CosAdd and top-1 accuracy.

All seven models were evaluated on identical
benchmark entries.

## Experimental Results

| Experiment | Spearman | Analogy accuracy | Training (s) |
|---|---:|---:|---:|
| E1 | 0.3502 | 2.41% | 69.29 |
| E2 | 0.3167 | 2.24% | 60.40 |
| E3 | 0.3830 | 3.00% | 67.23 |
| E4 | 0.3525 | 2.41% | 49.81 |
| E5 | 0.3586 | 2.94% | 104.57 |
| E6 | 0.3386 | 2.47% | 40.12 |
| E7 | 0.3486 | 4.30% | 104.35 |

All models achieved:

- Word similarity coverage: 80.40%
- Word analogy coverage: 23.43%
- Vocabulary size: 63,545

## Key Findings

- E3 achieved the highest word similarity correlation.
- E7 achieved the highest analogy accuracy.
- E4 maintained baseline analogy accuracy while reducing
  model size by 48.33%.
- E6 achieved the shortest training duration.
- E7 corrected 43 E1 errors but introduced 11 new errors,
  resulting in 32 additional correct predictions.

## Delta from Arabic Baseline

E3 increased Spearman correlation by 0.0329.

E7 increased analogy accuracy by 1.89 percentage points.

E4 reduced training duration by 28.11% and model
size by 48.33%.

E6 reduced training duration by 42.10%.

These are observed differences from single training
runs, not statistically established improvements.

## Reproducibility

- Original source commit recorded
- Dataset revision metadata preserved
- Sampling seed verified
- Training corpus SHA256 recorded
- Experiment configurations preserved
- Model SHA256 fingerprints recorded
- Identical evaluation entries verified
- Maximum Arabic token length: 48 bytes
- No tokens reached the checked truncation threshold

## Repository Structure

- configs/: Dataset and experiment configurations
- results/: Aggregate experimental results
- figures/: Generated visualizations
- logs/: Training logs
- notebooks/: Sanitized Colab notebooks
- scripts/: Notebook-exported Python source
- requirements.txt: Python dependencies
- references.md: Dataset and benchmark sources

## Reproduction Workflow

1. Install the required Python dependencies.
2. Prepare the SANAD corpus using notebook P8_02.
3. Train and evaluate E1 using notebook P8_03.
4. Train and evaluate E2-E7 using notebook P8_04.
5. Generate comparative results and figures.

The notebooks were developed in Google Colab.
Google Drive paths and environment setup may require
adjustment before execution.

The exported scripts are provided for inspection
and may require a Colab/IPython environment.

## Limitations

- Only 30% of the prepared corpus was used.
- Analogy coverage and absolute accuracy were low.
- Arabic morphological variants were retained.
- Benchmark spelling differences may affect coverage.
- One training run was performed per configuration.
- Colab CPU performance may vary between sessions.
- Hyperparameter interactions were not investigated.

## Data and Model Availability

Raw datasets, processed corpora, trained binary models
and individual benchmark predictions are retained
outside the GitHub repository.

Benchmark redistribution permissions have not been
fully verified. Aggregate results and source references
are provided instead.

