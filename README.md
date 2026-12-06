# P8 - Word Embeddings on a New Corpus

## Project Overview

This project investigates Word2Vec word embeddings through
baseline reproduction, corpus extension and hyperparameter
evaluation.

Course: ITML601
Project: P8
Scope: Tier 1

## Original Repository

- Repository: https://github.com/tmikolov/word2vec
- Pinned commit: 20c129a
- License: Apache-2.0

## Project Objectives

1. Reproduce the original English Word2Vec baseline.
2. Train Word2Vec on a new Arabic corpus.
3. Investigate the impact of window size, vector dimensions
   and negative sampling.
4. Evaluate embedding quality using word similarity
   and analogy tasks.
5. Analyze results, limitations and ethical considerations.

## Phase 1 - English Baseline

The English baseline uses the original Word2Vec C
implementation and the text8 corpus.

Corpus source:
https://mattmahoney.net/dc/text8.zip

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | CBOW |
| Vector dimensions | 200 |
| Window size | 8 |
| Negative samples | 25 |
| Hierarchical softmax | 0 |
| Subsampling | 0.0001 |
| Threads | 2 |
| Iterations | 15 |
| Vocabulary size | 71291 |
| Training words | 16718843 |
| Training duration | 1h 19min 10s |

### Computational Environment

- Platform: Google Colab
- Device: CPU
- Available CPU cores: 2
- RAM: 12 GiB
- GPU: Not used

Detailed software versions are documented in
experiments/baseline/environment.txt.

Software versions were recorded during evaluation
following a Colab runtime reset.

### Reproduction Instructions

Required tools:

- GCC
- GNU Make
- Git
- Bash
- wget
- unzip

Clone the project branch:

```bash
git clone -b p8-project https://github.com/munamaayoof-wq/word2vec.git
cd word2vec
```

Use a fresh local Linux working directory rather than
executing compiled binaries directly from Google Drive.

Train the baseline:

```bash
bash experiments/baseline/scripts/train_english_baseline.sh
```

Evaluate the trained model:

```bash
bash experiments/baseline/scripts/evaluate_english_baseline.sh
```

The evaluation script writes new evaluation logs.
Use a fresh checkout to preserve the original evidence.

The original implementation's random initialization
defaults are retained. Exact deterministic reproduction
is not guaranteed due to multithreaded training.

### Baseline Results

| Metric | Top 30000 | Full vocabulary |
|---|---:|---:|
| Overall accuracy | 52.31% | 43.17% |
| Semantic accuracy | 56.25% | 46.45% |
| Syntactic accuracy | 50.32% | 40.83% |
| Coverage | 62.77% | 91.21% |
| Total questions | 19544 | 19544 |
| Evaluated questions | 12268 | 17827 |
| Correct predictions | 6417 | 7696 |
| Skipped questions | 7276 | 1717 |
| Evaluation time (seconds) | 147 | 498 |

Both evaluations use the same trained model.

### Delta from Original Baseline

The following adjustments were made:

- Reduced training threads from 20 to 2 to accommodate
  Google Colab CPU resources.
- Used HTTPS and unzip for corpus download and extraction.
- Recorded experiment logs and structured results.
- Evaluated both restricted and full vocabulary using
  the evaluation options provided by the original repository.

No changes to the Word2Vec learning algorithm were intended.

### Reference Accuracy

No numerical reference accuracy for the specific text8
experiment was identified during the repository search.

The approximately 78% accuracy mentioned in the original
repository relates to a different, larger corpus and
evaluation vocabulary.

Therefore, procedural reproduction was completed,
but numerical matching could not be verified.

## Phase 2 - Arabic Corpus Extension

Status: Planned

The extension will investigate Word2Vec embeddings trained
on an Arabic corpus.

The planned hyperparameter experiments will investigate:

- Window size
- Vector dimensions
- Negative sampling

The final corpus, preprocessing steps, experimental
configurations and evaluation datasets will be documented
as the extension progresses.

## Experiment Evidence

All baseline documentation is available under:

experiments/baseline/

- environment.txt
- training_config.txt
- logs/
- scripts/
- results/

The trained binary model is stored separately in
Google Drive due to its size.

## Limitations

- Limited CPU resources.
- Exact deterministic reproduction is not guaranteed.
- Original text8 numerical reference accuracy was not found.
- Analogy accuracy depends on evaluation vocabulary coverage.
- Detailed training-day software versions were not recorded.

## References

Mikolov et al. (2013).
Efficient Estimation of Word Representations in Vector Space.

Mikolov et al. (2013).
Distributed Representations of Words and Phrases
and their Compositionality.

Original Word2Vec repository:
https://github.com/tmikolov/word2vec
