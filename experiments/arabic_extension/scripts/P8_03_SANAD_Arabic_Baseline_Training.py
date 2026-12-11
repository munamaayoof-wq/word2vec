#!/usr/bin/env python
# coding: utf-8

# # P8 – Word Embeddings on a New Corpus
# ## Phase 2: Arabic Word2Vec Baseline Training
# 
# Dataset: SANAD Arabic News Corpus
# Corpus: Stratified 30% sample
# Implementation: Original Word2Vec C implementation
# Architecture: CBOW
# Source commit: 20c129a
# Hardware: CPU
# Experiment ID: E1

# In[ ]:


from google.colab import drive
drive.mount('/content/gdrive', force_remount=True)


# In[ ]:


from pathlib import Path
import os

project_path = Path(
    "/content/gdrive/MyDrive/P8_Maryam"
)

corpus_path = (
    project_path / "data/processed/sanad_corpus.txt"
)

print("Drive mounted:",
      os.path.ismount("/content/gdrive"))

print("Project exists:", project_path.exists())

print("Training corpus exists:", corpus_path.exists())


# In[ ]:


from pathlib import Path
import os
import json
import hashlib
import subprocess
import time

project_path = Path(
    "/content/gdrive/MyDrive/P8_Maryam"
)

corpus_path = (
    project_path / "data/processed/sanad_corpus.txt"
)

models_path = project_path / "models"
results_path = project_path / "results"
logs_path = project_path / "logs"
evaluation_path = project_path / "data/evaluation"

for folder in [models_path, results_path, logs_path]:
    folder.mkdir(parents=True, exist_ok=True)

assert os.path.ismount("/content/gdrive")
assert corpus_path.is_file()

print("Project directory:", project_path)
print("Training corpus exists:", corpus_path.exists())
print("Models directory:", models_path)


# In[ ]:


corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

expected_hash = (
    "9c98db6ed439fea853173125ae794617be68cb19227cee54e50fedd2fa533500"
)

print("Corpus SHA256:", corpus_hash)
print("Hash matches:", corpus_hash == expected_hash)

assert corpus_hash == expected_hash


# In[ ]:


repo_path = Path("/content/word2vec")

if not repo_path.exists():
    subprocess.run([
        "git", "clone",
        "https://github.com/tmikolov/word2vec.git",
        str(repo_path)
    ], check=True)

subprocess.run([
    "git", "-C", str(repo_path),
    "checkout", "20c129a"
], check=True)

subprocess.run([
    "git", "-C", str(repo_path),
    "log", "-1", "--oneline"
], check=True)


# In[ ]:


subprocess.run(
    ["make", "word2vec"],
    cwd=repo_path,
    check=True
)

word2vec_path = repo_path / "word2vec"

print("Word2Vec executable exists:",
      word2vec_path.is_file())


# In[ ]:


get_ipython().system('lscpu')
get_ipython().system('free -h')


# In[ ]:


get_ipython().system('grep -n MAX_STRING /content/word2vec/word2vec.c')


# In[ ]:


max_token_bytes = 0
long_tokens = set()
long_token_occurrences = 0

with open(corpus_path, encoding="utf-8") as file:
    for line in file:
        for word in line.split():

            byte_length = len(word.encode("utf-8"))

            max_token_bytes = max(
                max_token_bytes, byte_length
            )

            if byte_length >= 99:
                long_tokens.add(word)
                long_token_occurrences += 1

print("Maximum token length in bytes:",
      max_token_bytes)

print("Unique tokens with 99 or more bytes:",
      len(long_tokens))

print("Occurrences of long tokens:",
      long_token_occurrences)


# In[ ]:


experiment_config = {
    "experiment_id": "E1",
    "dataset": "SANAD",
    "corpus_tokens": 4870715,
    "expected_vocabulary_size": 63544,
    "corpus_sha256": corpus_hash,
    "architecture": "CBOW",
    "cbow": 1,
    "size": 100,
    "window": 5,
    "negative": 5,
    "hs": 0,
    "sample": 0.0001,
    "iter": 5,
    "min_count": 5,
    "threads": 2,
    "binary": 1,
    "source_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_path,
        text=True
    ).strip()
}

with open(
    results_path / "E1_training_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(experiment_config, file, indent=4)

print(json.dumps(experiment_config, indent=4))


# In[ ]:


model_path = models_path / "E1_arabic_baseline.bin"

log_path = logs_path / "E1_training.log"

assert not model_path.exists(), (
    "E1 model already exists. Avoid overwriting it."
)

command = [
    str(word2vec_path),
    "-train", str(corpus_path),
    "-output", str(model_path),
    "-cbow", "1",
    "-size", "100",
    "-window", "5",
    "-negative", "5",
    "-hs", "0",
    "-sample", "0.0001",
    "-iter", "5",
    "-min-count", "5",
    "-threads", "2",
    "-binary", "1",
    "-debug", "2"
]

print("Starting Arabic Word2Vec baseline training...")

start_time = time.perf_counter()

with open(log_path, "w", encoding="utf-8") as log:

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace"
    )

    for line in process.stdout:
        print(line, end="")
        log.write(line)
        log.flush()

    return_code = process.wait()

training_time = time.perf_counter() - start_time

assert return_code == 0, "Training failed"

print("\nTraining completed successfully.")
print("Training time (seconds):", round(training_time, 2))
print("Training time (minutes):", round(training_time / 60, 2))
print("Model saved to:", model_path)


# In[ ]:


print("Model exists:", model_path.exists())

print(
    "Model size (MiB):",
    round(model_path.stat().st_size / (1024 ** 2), 2)
)

with open(model_path, "rb") as file:
    header = file.readline().decode("ascii")

actual_vocabulary, actual_dimensions = map(
    int, header.split()
)

print("Actual vocabulary size:", actual_vocabulary)
print("Actual vector dimensions:", actual_dimensions)


# In[ ]:


training_results = {
    "experiment_id": "E1",
    "status": "completed",
    "training_time_seconds": round(training_time, 2),
    "training_time_minutes": round(training_time / 60, 2),
    "actual_vocabulary_size": actual_vocabulary,
    "vector_dimensions": actual_dimensions,
    "model_size_bytes": model_path.stat().st_size,
    "model_sha256": hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()
}

with open(
    results_path / "E1_training_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(training_results, file, indent=4)

print(json.dumps(training_results, indent=4))


# In[ ]:


get_ipython().system('pip install -q gensim')


# In[ ]:


import numpy as np
import pandas as pd

from gensim.models import KeyedVectors
from scipy.stats import spearmanr


# In[ ]:


model_path = (
    project_path / "models/E1_arabic_baseline.bin"
)

arabic_model = KeyedVectors.load_word2vec_format(
    str(model_path),
    binary=True
)

print("Model loaded successfully.")
print("Vocabulary size:", len(arabic_model))
print("Vector dimensions:", arabic_model.vector_size)
print("Sentence boundary token:",
      "</s>" in arabic_model)
print("All vectors finite:",
      np.isfinite(arabic_model.vectors).all())


# In[ ]:


test_words = [
    "البحرين",
    "السعودية",
    "اقتصاد",
    "سياسة",
    "كرة",
    "طبيب",
    "مدرسة",
    "تكنولوجيا"
]

for word in test_words:

    print("\nTarget word:", word)

    if word in arabic_model:

        for similar_word, score in arabic_model.most_similar(
            word, topn=5
        ):
            print(
                similar_word,
                round(float(score), 4)
            )

    else:
        print("Out of vocabulary")


# In[ ]:


evaluation_path = project_path / "data/evaluation"
prepared_path = evaluation_path / "prepared"

df_similarity = pd.read_csv(
    prepared_path / "arabic_wordsim353_normalized.csv"
)

df_analogy = pd.read_csv(
    prepared_path / "arabic_analogy_normalized.csv"
)

print("Similarity pairs:", len(df_similarity))
print("Analogy questions:", len(df_analogy))


# In[ ]:


df_similarity["actual_coverage"] = (
    df_similarity["word1_normalized"]
    .isin(arabic_model.key_to_index)
    &
    df_similarity["word2_normalized"]
    .isin(arabic_model.key_to_index)
)

covered_similarity = df_similarity[
    df_similarity["actual_coverage"]
].copy()

print("Total valid pairs:", len(df_similarity))
print("Covered pairs:", len(covered_similarity))

print(
    "Actual coverage (%):",
    round(
        len(covered_similarity)
        / len(df_similarity) * 100,
        2
    )
)


# In[ ]:


covered_similarity["predicted_similarity"] = [
    float(arabic_model.similarity(word1, word2))

    for word1, word2 in zip(
        covered_similarity["word1_normalized"],
        covered_similarity["word2_normalized"]
    )
]

spearman_correlation, p_value = spearmanr(
    covered_similarity["score"],
    covered_similarity["predicted_similarity"]
)

print(
    "Spearman correlation:",
    round(float(spearman_correlation), 4)
)

print("P-value:", p_value)

display(covered_similarity.head(10))


# In[ ]:


similarity_results = {
    "experiment_id": "E1",
    "benchmark": "Arabic WordSim-353",
    "total_valid_pairs": int(len(df_similarity)),
    "covered_pairs": int(len(covered_similarity)),
    "coverage_percentage": round(
        len(covered_similarity)
        / len(df_similarity) * 100, 2
    ),
    "spearman_correlation": float(
        spearman_correlation
    ),
    "p_value": float(p_value)
}

with open(
    results_path / "E1_similarity_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(similarity_results, file, indent=4)

covered_similarity.to_csv(
    results_path / "E1_similarity_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print(json.dumps(similarity_results, indent=4))


# In[ ]:


analogy_columns = [
    "word1",
    "word2",
    "word3",
    "word4"
]

# Convert vocabulary dictionary into a set
model_vocabulary = set(
    arabic_model.key_to_index.keys()
)

# Calculate corrected coverage
df_analogy["actual_coverage"] = (
    df_analogy[analogy_columns]
    .isin(model_vocabulary)
    .all(axis=1)
)

covered_analogy = df_analogy[
    df_analogy["actual_coverage"]
].copy()

actual_analogy_coverage = (
    len(covered_analogy)
    / len(df_analogy) * 100
)

print("Total valid questions:", len(df_analogy))
print("Covered questions:", len(covered_analogy))

print("Uncovered questions:",
      len(df_analogy) - len(covered_analogy))

print("Actual analogy coverage (%):",
      round(actual_analogy_coverage, 2))


# In[ ]:


print(
    "Coverage mismatches:",
    (
        df_analogy["in_vocabulary"]
        != df_analogy["actual_coverage"]
    ).sum()
)


# In[ ]:


print(df_analogy.columns.tolist())

display(df_analogy.head(10))

print(df_analogy.dtypes)


# In[ ]:


#Prepare normalized word vectors
import numpy as np
import time

normalized_vectors = (
    arabic_model.get_normed_vectors()
)

print("Normalized vector matrix:",
      normalized_vectors.shape)

print("All vectors finite:",
      np.isfinite(normalized_vectors).all())

assert np.isfinite(normalized_vectors).all()


# In[ ]:


#Evaluate all covered analogy questions

start_time = time.perf_counter()

batch_size = 64

predictions = []
prediction_scores = []

boundary_index = (
    arabic_model.key_to_index.get("</s>")
)

for start in range(
    0, len(covered_analogy), batch_size
):

    batch = covered_analogy.iloc[
        start:start + batch_size
    ]

    indices = np.array([
        [
            arabic_model.key_to_index[word]
            for word in row
        ]
        for row in batch[analogy_columns]
        .itertuples(index=False, name=None)
    ])

    # Calculate b - a + c
    query_vectors = (
        normalized_vectors[indices[:, 1]]
        - normalized_vectors[indices[:, 0]]
        + normalized_vectors[indices[:, 2]]
    )

    query_norms = np.linalg.norm(
        query_vectors,
        axis=1,
        keepdims=True
    )

    query_vectors = query_vectors / np.maximum(
        query_norms, 1e-12
    )

    # Compare against the entire vocabulary
    scores = (
        query_vectors @ normalized_vectors.T
    )

    # Exclude the three input words
    rows = np.arange(len(batch))

    for col in range(3):
        scores[rows, indices[:, col]] = -np.inf

    # Exclude sentence-boundary token
    if boundary_index is not None:
        scores[:, boundary_index] = -np.inf

    best_indices = np.argmax(scores, axis=1)

    predictions.extend([
        arabic_model.index_to_key[index]
        for index in best_indices
    ])

    prediction_scores.extend(
        scores[rows, best_indices].tolist()
    )

    print(
        f"Evaluated "
        f"{min(start + batch_size, len(covered_analogy))}"
        f"/{len(covered_analogy)}"
    )

analogy_evaluation_time = (
    time.perf_counter() - start_time
)

covered_analogy["predicted_word"] = predictions

covered_analogy["prediction_score"] = (
    prediction_scores
)

covered_analogy["correct"] = (
    covered_analogy["predicted_word"]
    == covered_analogy["word4"]
)

print("\nAnalogy evaluation completed.")

print("Evaluation time (seconds):",
      round(analogy_evaluation_time, 2))


# In[ ]:


#Calculate analogy accuracy

correct_answers = int(
    covered_analogy["correct"].sum()
)

incorrect_answers = (
    len(covered_analogy) - correct_answers
)

analogy_accuracy = (
    correct_answers / len(covered_analogy)
    * 100
)

overall_success_rate = (
    correct_answers / len(df_analogy)
    * 100
)

print("Evaluated questions:",
      len(covered_analogy))

print("Correct predictions:", correct_answers)

print("Incorrect predictions:", incorrect_answers)

print("Top-1 analogy accuracy (%):",
      round(analogy_accuracy, 2))

print("Actual coverage (%):",
      round(actual_analogy_coverage, 2))

print("Overall success rate (%):",
      round(overall_success_rate, 2))


# In[ ]:


#Evaluate performance by category
category_results = (
    df_analogy.groupby("category")
    .agg(
        total_questions=("word1", "size"),
        covered_questions=("actual_coverage", "sum")
    )
)

category_correct = (
    covered_analogy.groupby("category")["correct"]
    .sum()
)

category_results["correct_answers"] = (
    category_correct
    .reindex(category_results.index)
    .fillna(0)
    .astype(int)
)

category_results["coverage_percentage"] = (
    category_results["covered_questions"]
    / category_results["total_questions"]
    * 100
).round(2)

category_results["accuracy_percentage"] = (
    category_results["correct_answers"]
    / category_results["covered_questions"]
    .replace(0, np.nan)
    * 100
).round(2)

display(category_results)


# In[ ]:


#Inspect correct and incorrect predictions
display(
    covered_analogy[
        covered_analogy["correct"]
    ][
        [
            "category",
            "word1",
            "word2",
            "word3",
            "word4",
            "predicted_word"
        ]
    ].head(10)
)


# In[ ]:


#incorrect predictions

display(
    covered_analogy[
        ~covered_analogy["correct"]
    ][
        [
            "category",
            "word1",
            "word2",
            "word3",
            "word4",
            "predicted_word"
        ]
    ].head(10)
)


# In[ ]:


#Save analogy evaluation results
import json

analogy_results = {
    "experiment_id": "E1",
    "benchmark": "Arabic analogy benchmark",
    "evaluation_method": "3CosAdd",
    "total_valid_questions": int(len(df_analogy)),
    "covered_questions": int(len(covered_analogy)),
    "uncovered_questions": int(
        len(df_analogy) - len(covered_analogy)
    ),
    "correct_predictions": correct_answers,
    "incorrect_predictions": incorrect_answers,
    "coverage_percentage": round(
        actual_analogy_coverage, 2
    ),
    "accuracy_percentage": round(
        analogy_accuracy, 2
    ),
    "overall_success_rate_percentage": round(
        overall_success_rate, 2
    ),
    "evaluation_time_seconds": round(
        analogy_evaluation_time, 2
    )
}

with open(
    results_path / "E1_analogy_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(analogy_results, file, indent=4)

covered_analogy.to_csv(
    results_path / "E1_analogy_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

category_results.to_csv(
    results_path / "E1_analogy_category_results.csv",
    encoding="utf-8-sig"
)

print(json.dumps(analogy_results, indent=4))


# In[ ]:


get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/results/E1*')

