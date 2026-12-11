#!/usr/bin/env python
# coding: utf-8

# # P8 – Word Embeddings on a New Corpus
# ## Phase 3: Arabic Word2Vec Hyperparameter Experiments
# 
# Dataset: SANAD Arabic News Corpus
# Implementation: Original Word2Vec C implementation
# Architecture: CBOW
# Experimental design: One-factor-at-a-time
# Experiments: E2–E7
# Reference model: E1
# Hardware: CPU

# In[ ]:


from google.colab import drive

drive.mount('/content/gdrive')


# In[ ]:


get_ipython().run_line_magic('pip', 'install -q gensim')


# In[ ]:


#Restore project paths and libraries

from pathlib import Path

import os
import json
import time
import hashlib
import subprocess
import numpy as np
import pandas as pd

from gensim.models import KeyedVectors
from scipy.stats import spearmanr

assert os.path.ismount("/content/gdrive")

project_path = Path(
    "/content/gdrive/MyDrive/P8_Maryam"
)

corpus_path = (
    project_path / "data/processed/sanad_corpus.txt"
)

models_path = project_path / "models"
results_path = project_path / "results"
logs_path = project_path / "logs"

prepared_path = (
    project_path / "data/evaluation/prepared"
)

print("Training corpus exists:", corpus_path.exists())

print("E1 model exists:",
      (models_path / "E1_arabic_baseline.bin").exists())

print("Prepared similarity benchmark exists:",
      (prepared_path /
       "arabic_wordsim353_normalized.csv").exists())

print("Prepared analogy benchmark exists:",
      (prepared_path /
       "arabic_analogy_normalized.csv").exists())


# In[ ]:


#Verify the E1 baseline results

for name in [
    "training_config",
    "training_results",
    "similarity_results",
    "analogy_results"
]:

    file_path = results_path / f"E1_{name}.json"

    print("\n", name)

    with open(file_path, encoding="utf-8") as file:
        print(json.dumps(
            json.load(file),
            indent=4
        ))


# In[ ]:


#Restore and compile Word2Vec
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

subprocess.run(
    ["make", "word2vec"],
    cwd=repo_path,
    check=True
)

word2vec_path = repo_path / "word2vec"

print("Word2Vec executable exists:",
      word2vec_path.is_file())


# In[ ]:


#Define the experimental configurations
experiments = [
    {
        "experiment_id": "E2",
        "size": 100,
        "window": 2,
        "negative": 5
    },
    {
        "experiment_id": "E3",
        "size": 100,
        "window": 10,
        "negative": 5
    },
    {
        "experiment_id": "E4",
        "size": 50,
        "window": 5,
        "negative": 5
    },
    {
        "experiment_id": "E5",
        "size": 200,
        "window": 5,
        "negative": 5
    },
    {
        "experiment_id": "E6",
        "size": 100,
        "window": 5,
        "negative": 2
    },
    {
        "experiment_id": "E7",
        "size": 100,
        "window": 5,
        "negative": 10
    }
]

display(pd.DataFrame(experiments))


# In[ ]:


#Define the constant training parameters

fixed_parameters = {
    "cbow": 1,
    "hs": 0,
    "sample": 0.0001,
    "iter": 5,
    "min_count": 5,
    "threads": 2,
    "binary": 1
}

print(json.dumps(fixed_parameters, indent=4))


# In[ ]:


#Save the experimental design

experimental_design = {
    "baseline": "E1",
    "design": "One-factor-at-a-time",
    "fixed_parameters": fixed_parameters,
    "experiments": experiments
}

with open(
    results_path / "experimental_design.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        experimental_design,
        file,
        indent=4
    )

print("Experimental design saved successfully.")


# In[ ]:


#Verify the corpus and load the benchmarks

corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

expected_hash = (
    "9c98db6ed439fea853173125ae794617be68cb19227cee54e50fedd2fa533500"
)

assert corpus_hash == expected_hash

df_similarity = pd.read_csv(
    prepared_path / "arabic_wordsim353_normalized.csv",
    encoding="utf-8-sig"
)

df_analogy = pd.read_csv(
    prepared_path / "arabic_analogy_normalized.csv",
    encoding="utf-8-sig"
)

assert len(df_similarity) == 352
assert len(df_analogy) == 7248

print("Corpus integrity verified.")
print("Similarity pairs:", len(df_similarity))
print("Analogy questions:", len(df_analogy))


# In[ ]:


#Create the automated training function

def train_model(config):

    experiment_id = config["experiment_id"]

    model_path = models_path / f"{experiment_id}_arabic.bin"

    log_path = logs_path / f"{experiment_id}_training.log"

    temporary_model = models_path / f"{experiment_id}_arabic.tmp"

    if model_path.exists():
        raise FileExistsError(
            f"{experiment_id} already exists. "
            "Avoid overwriting previous experiments."
        )

    full_config = {
        **fixed_parameters,
        **config,
        "dataset": "SANAD",
        "corpus_sha256": corpus_hash,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_path,
            text=True
        ).strip()
    }

    command = [
        str(word2vec_path),
        "-train", str(corpus_path),
        "-output", str(temporary_model),
        "-cbow", str(full_config["cbow"]),
        "-size", str(full_config["size"]),
        "-window", str(full_config["window"]),
        "-negative", str(full_config["negative"]),
        "-hs", str(full_config["hs"]),
        "-sample", str(full_config["sample"]),
        "-iter", str(full_config["iter"]),
        "-min-count", str(full_config["min_count"]),
        "-threads", str(full_config["threads"]),
        "-binary", str(full_config["binary"]),
        "-debug", "2"
    ]

    print(f"\nTraining {experiment_id}...")

    start_time = time.perf_counter()

    with open(log_path, "w", encoding="utf-8") as log:

        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )

    training_time = time.perf_counter() - start_time

    with open(temporary_model, "rb") as file:
        vocabulary_size, dimensions = map(
            int, file.readline().split()
        )

    assert dimensions == config["size"]

    temporary_model.rename(model_path)

    training_results = {
        "experiment_id": experiment_id,
        "status": "completed",
        "training_time_seconds": round(training_time, 2),
        "actual_vocabulary_size": vocabulary_size,
        "vector_dimensions": dimensions,
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()
    }

    with open(
        results_path / f"{experiment_id}_training_config.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(full_config, file, indent=4)

    with open(
        results_path / f"{experiment_id}_training_results.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(training_results, file, indent=4)

    print(f"{experiment_id} training completed.")
    print("Training time:", round(training_time, 2), "seconds")
    print("Vocabulary size:", vocabulary_size)

    return model_path, training_results


# In[ ]:


#Create the word similarity evaluation function

def evaluate_similarity(model, experiment_id):

    data = df_similarity.copy()

    vocabulary = set(model.key_to_index)

    data["actual_coverage"] = (
        data["word1_normalized"].isin(vocabulary)
        &
        data["word2_normalized"].isin(vocabulary)
    )

    covered = data[data["actual_coverage"]].copy()

    assert len(covered) >= 2

    covered["predicted_similarity"] = [
        float(model.similarity(w1, w2))
        for w1, w2 in zip(
            covered["word1_normalized"],
            covered["word2_normalized"]
        )
    ]

    correlation, p_value = spearmanr(
        covered["score"],
        covered["predicted_similarity"]
    )

    assert np.isfinite(correlation)

    results = {
        "experiment_id": experiment_id,
        "benchmark": "Arabic WordSim-353",
        "total_valid_pairs": len(data),
        "covered_pairs": len(covered),
        "coverage_percentage": round(
            len(covered) / len(data) * 100, 2
        ),
        "spearman_correlation": float(correlation),
        "p_value": float(p_value)
    }

    with open(
        results_path / f"{experiment_id}_similarity_results.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    covered.to_csv(
        results_path / f"{experiment_id}_similarity_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Spearman correlation:", round(correlation, 4))
    print("Similarity coverage:", results["coverage_percentage"])

    return results


# In[ ]:


#Create the analogy evaluation function

def evaluate_analogy(model, experiment_id):

    data = df_analogy.copy()

    columns = ["word1", "word2", "word3", "word4"]

    # Corrected vocabulary membership
    vocabulary = set(model.key_to_index)

    data["actual_coverage"] = (
        data[columns]
        .isin(vocabulary)
        .all(axis=1)
    )

    covered = data[data["actual_coverage"]].copy()

    assert len(covered) > 0

    start_time = time.perf_counter()

    normalized_vectors = model.get_normed_vectors()

    assert np.isfinite(normalized_vectors).all()

    boundary_index = model.key_to_index.get("</s>")

    predictions = []
    prediction_scores = []

    batch_size = 64

    for start in range(0, len(covered), batch_size):

        batch = covered.iloc[start:start + batch_size]

        indices = np.array([
            [model.key_to_index[word] for word in row]
            for row in batch[columns].itertuples(
                index=False, name=None
            )
        ])

        queries = (
            normalized_vectors[indices[:, 1]]
            - normalized_vectors[indices[:, 0]]
            + normalized_vectors[indices[:, 2]]
        )

        queries = queries / np.maximum(
            np.linalg.norm(
                queries, axis=1, keepdims=True
            ),
            1e-12
        )

        scores = queries @ normalized_vectors.T

        rows = np.arange(len(batch))

        for col in range(3):
            scores[rows, indices[:, col]] = -np.inf

        if boundary_index is not None:
            scores[:, boundary_index] = -np.inf

        best_indices = np.argmax(scores, axis=1)

        predictions.extend([
            model.index_to_key[index]
            for index in best_indices
        ])

        prediction_scores.extend(
            scores[rows, best_indices].tolist()
        )

    evaluation_time = time.perf_counter() - start_time

    covered["predicted_word"] = predictions
    covered["prediction_score"] = prediction_scores

    covered["correct"] = (
        covered["predicted_word"] == covered["word4"]
    )

    correct_answers = int(covered["correct"].sum())

    results = {
        "experiment_id": experiment_id,
        "benchmark": "Arabic analogy benchmark",
        "evaluation_method": "3CosAdd",
        "total_valid_questions": len(data),
        "covered_questions": len(covered),
        "uncovered_questions": len(data) - len(covered),
        "correct_predictions": correct_answers,
        "incorrect_predictions": len(covered) - correct_answers,
        "coverage_percentage": round(
            len(covered) / len(data) * 100, 2
        ),
        "accuracy_percentage": round(
            correct_answers / len(covered) * 100, 2
        ),
        "overall_success_rate_percentage": round(
            correct_answers / len(data) * 100, 2
        ),
        "evaluation_time_seconds": round(evaluation_time, 2)
    }

    with open(
        results_path / f"{experiment_id}_analogy_results.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    covered.to_csv(
        results_path / f"{experiment_id}_analogy_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Category-level evaluation
    category_results = data.groupby("category").agg(
        total_questions=("word1", "size"),
        covered_questions=("actual_coverage", "sum")
    )

    category_results["correct_answers"] = (
        covered.groupby("category")["correct"]
        .sum()
        .reindex(category_results.index)
        .fillna(0)
        .astype(int)
    )

    category_results["coverage_percentage"] = (
        category_results["covered_questions"]
        / category_results["total_questions"] * 100
    ).round(2)

    category_results["accuracy_percentage"] = (
        category_results["correct_answers"]
        / category_results["covered_questions"]
        .replace(0, np.nan) * 100
    ).round(2)

    category_results.to_csv(
        results_path / f"{experiment_id}_analogy_category_results.csv",
        encoding="utf-8-sig"
    )

    print("Analogy accuracy:", results["accuracy_percentage"])
    print("Analogy coverage:", results["coverage_percentage"])
    print("Correct predictions:", correct_answers)

    return results


# In[ ]:


#Validate the automated pipeline using E1

baseline_model = KeyedVectors.load_word2vec_format(
    str(models_path / "E1_arabic_baseline.bin"),
    binary=True
)

assert len(baseline_model) == 63545
assert baseline_model.vector_size == 100
assert np.isfinite(baseline_model.vectors).all()

baseline_similarity = evaluate_similarity(
    baseline_model,
    "E1_validation"
)

baseline_analogy = evaluate_analogy(
    baseline_model,
    "E1_validation"
)


# In[ ]:


#verficiation

assert np.isclose(
    baseline_similarity["spearman_correlation"],
    0.3501535707205625,
    atol=1e-6
)

assert baseline_similarity["covered_pairs"] == 283

assert baseline_analogy["covered_questions"] == 1698

assert baseline_analogy["correct_predictions"] == 41

print("Automated evaluation pipeline validated successfully.")


# In[ ]:


#Train and evaluate E2–E7 automatically

import gc

all_experiment_results = []

for config in experiments:

    experiment_id = config["experiment_id"]

    print("\n" + "=" * 60)
    print("Starting experiment:", experiment_id)
    print("=" * 60)

    model_path, training_results = train_model(config)

    model = KeyedVectors.load_word2vec_format(
        str(model_path),
        binary=True
    )

    assert model.vector_size == config["size"]
    assert np.isfinite(model.vectors).all()

    similarity_results = evaluate_similarity(
        model, experiment_id
    )

    analogy_results = evaluate_analogy(
        model, experiment_id
    )

    summary = {
        "experiment_id": experiment_id,
        "dimensions": config["size"],
        "window": config["window"],
        "negative": config["negative"],
        "training_time_seconds":
            training_results["training_time_seconds"],
        "vocabulary_size":
            training_results["actual_vocabulary_size"],
        "model_size_bytes":
            training_results["model_size_bytes"],
        "spearman_correlation":
            similarity_results["spearman_correlation"],
        "similarity_coverage":
            similarity_results["coverage_percentage"],
        "analogy_accuracy":
            analogy_results["accuracy_percentage"],
        "analogy_coverage":
            analogy_results["coverage_percentage"],
        "analogy_correct":
            analogy_results["correct_predictions"],
        "overall_success_rate":
            analogy_results["overall_success_rate_percentage"]
    }

    all_experiment_results.append(summary)

    # Save progress after every completed experiment
    pd.DataFrame(all_experiment_results).to_csv(
        results_path / "E2_E7_experiment_summary.csv",
        index=False
    )

    del model
    gc.collect()

    print(f"{experiment_id} completed successfully.")

print("\nAll six experiments completed.")

display(pd.DataFrame(all_experiment_results))


# In[ ]:


#Comparative Analysis and Visualization
#Combine E1–E7 results
import pandas as pd
import json
import numpy as np

def load_json(filename):

    with open(
        results_path / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


baseline_config = load_json(
    "E1_training_config.json"
)

baseline_training = load_json(
    "E1_training_results.json"
)

baseline_similarity = load_json(
    "E1_similarity_results.json"
)

baseline_analogy = load_json(
    "E1_analogy_results.json"
)

baseline_summary = {
    "experiment_id": "E1",
    "dimensions": baseline_config["size"],
    "window": baseline_config["window"],
    "negative": baseline_config["negative"],
    "training_time_seconds":
        baseline_training["training_time_seconds"],
    "vocabulary_size":
        baseline_training["actual_vocabulary_size"],
    "model_size_bytes":
        baseline_training["model_size_bytes"],
    "spearman_correlation":
        baseline_similarity["spearman_correlation"],
    "similarity_coverage":
        baseline_similarity["coverage_percentage"],
    "analogy_accuracy":
        baseline_analogy["accuracy_percentage"],
    "analogy_coverage":
        baseline_analogy["coverage_percentage"],
    "analogy_correct":
        baseline_analogy["correct_predictions"],
    "overall_success_rate":
        baseline_analogy["overall_success_rate_percentage"]
}

df_remaining = pd.read_csv(
    results_path / "E2_E7_experiment_summary.csv"
)

df_all = pd.concat(
    [
        pd.DataFrame([baseline_summary]),
        df_remaining
    ],
    ignore_index=True
)

df_all = df_all.sort_values(
    "experiment_id"
).reset_index(drop=True)

assert len(df_all) == 7
assert df_all["experiment_id"].is_unique

display(df_all)


# In[ ]:


#Calculate the delta from baseline

baseline = df_all.loc[
    df_all["experiment_id"] == "E1"
].iloc[0]

df_all["delta_spearman"] = (
    df_all["spearman_correlation"]
    - baseline["spearman_correlation"]
)

df_all["delta_analogy_accuracy_pp"] = (
    df_all["analogy_accuracy"]
    - baseline["analogy_accuracy"]
)

df_all["delta_correct_predictions"] = (
    df_all["analogy_correct"]
    - baseline["analogy_correct"]
)

df_all["training_time_change_pct"] = (
    (
        df_all["training_time_seconds"]
        / baseline["training_time_seconds"]
    ) - 1
) * 100

df_all["model_size_mib"] = (
    df_all["model_size_bytes"] / (1024 ** 2)
)

df_all["model_size_change_pct"] = (
    (
        df_all["model_size_bytes"]
        / baseline["model_size_bytes"]
    ) - 1
) * 100

display(df_all[[
    "experiment_id",
    "delta_spearman",
    "delta_analogy_accuracy_pp",
    "delta_correct_predictions",
    "training_time_change_pct",
    "model_size_change_pct"
]].round(4))


# In[ ]:


#Save the complete comparison table

df_all.to_csv(
    results_path / "E1_E7_complete_results.csv",
    index=False,
    encoding="utf-8-sig"
)

df_all[[
    "experiment_id",
    "delta_spearman",
    "delta_analogy_accuracy_pp",
    "delta_correct_predictions",
    "training_time_change_pct",
    "model_size_change_pct"
]].to_csv(
    results_path / "E1_E7_delta_from_baseline.csv",
    index=False
)

print("Complete experimental results saved.")
print("Delta from baseline saved.")


# In[ ]:


#Verify evaluation consistency
for column in [
    "vocabulary_size",
    "similarity_coverage",
    "analogy_coverage"
]:

    print(
        column,
        df_all[column].unique()
    )

    assert df_all[column].nunique() == 1


# In[ ]:


#Verify that every experiment evaluated identical benchmark entries.
def benchmark_entries(exp_id, task, columns):

    data = pd.read_csv(
        results_path /
        f"{exp_id}_{task}_predictions.csv"
    )

    return data[columns].reset_index(drop=True)


for task, columns in [
    (
        "similarity",
        ["#id", "word1_normalized", "word2_normalized"]
    ),
    (
        "analogy",
        ["category", "word1", "word2", "word3", "word4"]
    )
]:

    reference = benchmark_entries(
        "E1", task, columns
    )

    for exp_id in df_all["experiment_id"]:

        current = benchmark_entries(
            exp_id, task, columns
        )

        assert reference.equals(current), (
            f"{exp_id}: {task} entries differ"
        )

    print(
        f"{task}: identical evaluation entries "
        "across all seven models."
    )


# In[ ]:


#Generate figures
#Figure 1 – Word similarity performance

import matplotlib.pyplot as plt

figures_path = project_path / "figures"

figures_path.mkdir(
    parents=True,
    exist_ok=True
)

plt.figure(figsize=(8, 4))

bars = plt.bar(
    df_all["experiment_id"],
    df_all["spearman_correlation"]
)

plt.bar_label(
    bars,
    fmt="%.4f",
    padding=3,
    fontsize=9
)

plt.axhline(
    baseline["spearman_correlation"],
    linestyle="--",
    label="E1 baseline"
)

plt.ylabel("Spearman correlation")
plt.xlabel("Experiment")
plt.title("Arabic WordSim-353 Performance")
plt.ylim(0, 0.45)
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_path / "word_similarity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


#Figure 2 – Word analogy performance
plt.figure(figsize=(8, 4))

bars = plt.bar(
    df_all["experiment_id"],
    df_all["analogy_accuracy"]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3,
    fontsize=9
)

plt.axhline(
    baseline["analogy_accuracy"],
    linestyle="--",
    label="E1 baseline"
)

plt.ylabel("Top-1 analogy accuracy (%)")
plt.xlabel("Experiment")
plt.title("Arabic Word Analogy Performance")
plt.ylim(0, 5)
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_path / "word_analogy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


#Figure 3 – Training time comparison
plt.figure(figsize=(8, 4))

bars = plt.bar(
    df_all["experiment_id"],
    df_all["training_time_seconds"]
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=3,
    fontsize=9
)

plt.ylabel("Training time (seconds)")
plt.xlabel("Experiment")
plt.title("Word2Vec Training Time Comparison")
plt.ylim(
    0,
    df_all["training_time_seconds"].max() * 1.2
)

plt.tight_layout()

plt.savefig(
    figures_path / "training_time_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


#Figure 4 – Model size comparison

plt.figure(figsize=(8, 4))

bars = plt.bar(
    df_all["experiment_id"],
    df_all["model_size_mib"]
)

plt.bar_label(
    bars,
    fmt="%.2f",
    padding=3,
    fontsize=9
)

plt.ylabel("Model size (MiB)")
plt.xlabel("Experiment")
plt.title("Word2Vec Model Storage Comparison")

plt.ylim(
    0,
    df_all["model_size_mib"].max() * 1.2
)

plt.tight_layout()

plt.savefig(
    figures_path / "model_size_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


#Verify the saved outputs
get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/figures/')

get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/results/E1_E7*')


# In[ ]:


#Category-level analogy analysis
#Combine category-level results

category_frames = []

for exp_id in df_all["experiment_id"]:

    category_data = pd.read_csv(
        results_path /
        f"{exp_id}_analogy_category_results.csv"
    )

    category_data.insert(
        0, "experiment_id", exp_id
    )

    category_frames.append(category_data)

df_categories = pd.concat(
    category_frames,
    ignore_index=True
)

display(df_categories)


# In[ ]:


#Compare E1 and E7 by category

category_comparison = df_categories.pivot(
    index="category",
    columns="experiment_id",
    values="accuracy_percentage"
)

display(category_comparison.round(2))


# In[ ]:


#Calculate the improvement
category_delta = category_comparison[
    ["E1", "E7"]
].copy()

category_delta["delta_accuracy_pp"] = (
    category_delta["E7"]
    - category_delta["E1"]
)

display(
    category_delta.sort_values(
        "delta_accuracy_pp",
        ascending=False
    ).round(2)
)


# In[ ]:


#Compare the number of correct predictions
category_correct = df_categories.pivot(
    index="category",
    columns="experiment_id",
    values="correct_answers"
)

display(category_correct)


# In[ ]:


#Save category-level analysis

df_categories.to_csv(
    results_path /
    "E1_E7_analogy_category_results.csv",
    index=False,
    encoding="utf-8-sig"
)

category_comparison.to_csv(
    results_path /
    "analogy_category_comparison.csv",
    encoding="utf-8-sig"
)

category_delta.to_csv(
    results_path /
    "E1_E7_category_delta.csv",
    encoding="utf-8-sig"
)

print("Category-level analysis saved.")


# In[ ]:


#Error analysis

e1_predictions = pd.read_csv(
    results_path / "E1_analogy_predictions.csv"
)

e7_predictions = pd.read_csv(
    results_path / "E7_analogy_predictions.csv"
)

question_columns = [
    "category", "word1",
    "word2", "word3", "word4"
]

assert e1_predictions[question_columns].equals(
    e7_predictions[question_columns]
)

improved_questions = (
    ~e1_predictions["correct"]
    & e7_predictions["correct"]
)

comparison = e7_predictions.loc[
    improved_questions,
    question_columns
].copy()

comparison["E1_prediction"] = (
    e1_predictions.loc[
        improved_questions,
        "predicted_word"
    ]
)

comparison["E7_prediction"] = (
    e7_predictions.loc[
        improved_questions,
        "predicted_word"
    ]
)

print(
    "Questions corrected by E7:",
    len(comparison)
)

display(comparison.head(15))


# In[ ]:


#check whether E7 introduced new errors
regressed_questions = (
    e1_predictions["correct"]
    & ~e7_predictions["correct"]
)

print(
    "Questions corrected by E7:",
    improved_questions.sum()
)

print(
    "Questions correct in E1 but incorrect in E7:",
    regressed_questions.sum()
)

print(
    "Net improvement:",
    improved_questions.sum()
    - regressed_questions.sum()
)


# In[ ]:


#save the imporved example
comparison.to_csv(
    results_path / "E1_E7_error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Error analysis saved.")


# In[ ]:


#Finalize the error analysis

both_correct = (
    e1_predictions["correct"]
    & e7_predictions["correct"]
).sum()

both_incorrect = (
    ~e1_predictions["correct"]
    & ~e7_predictions["correct"]
).sum()

improved = (
    ~e1_predictions["correct"]
    & e7_predictions["correct"]
).sum()

regressed = (
    e1_predictions["correct"]
    & ~e7_predictions["correct"]
).sum()

print("Both correct:", both_correct)
print("Both incorrect:", both_incorrect)
print("Corrected by E7:", improved)
print("New errors in E7:", regressed)
print("Net improvement:", improved - regressed)

assert improved - regressed == 32

assert (
    both_correct + both_incorrect
    + improved + regressed
) == 1698


# In[ ]:


#save the result

error_summary = {
    "comparison": "E1 versus E7",
    "evaluated_questions": 1698,
    "both_correct": int(both_correct),
    "both_incorrect": int(both_incorrect),
    "corrected_by_E7": int(improved),
    "new_errors_in_E7": int(regressed),
    "net_improvement": int(improved - regressed)
}

with open(
    results_path / "E1_E7_error_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(error_summary, file, indent=4)

print(json.dumps(error_summary, indent=4))


# In[ ]:


#Final reproducibility checks
#Verify the long-token statistics

from collections import Counter

long_token_counts = Counter()
max_token_bytes = 0

with open(corpus_path, encoding="utf-8") as file:
    for line in file:
        for word in line.split():

            length = len(word.encode("utf-8"))

            max_token_bytes = max(
                max_token_bytes, length
            )

            if length >= 99:
                long_token_counts[word] += 1

token_compatibility = {
    "maximum_token_bytes": max_token_bytes,
    "unique_tokens_at_least_99_bytes":
        len(long_token_counts),
    "occurrences_at_least_99_bytes":
        sum(long_token_counts.values())
}

print(json.dumps(token_compatibility, indent=4))


# In[ ]:


with open(
    results_path / "token_compatibility.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(token_compatibility, file, indent=4)


# In[ ]:


#Verify the actual sampling seed

processed_path = project_path / "data/processed"

df_full = pd.read_parquet(
    processed_path / "sanad_processed.parquet"
)

df_saved_sample = pd.read_parquet(
    processed_path / "sanad_sampled.parquet"
)

for seed in [10, 42]:

    reconstructed_sample = (
        df_full.groupby(
            "label", group_keys=False
        )
        .sample(
            frac=0.30,
            random_state=seed
        )
        .sample(
            frac=1,
            random_state=seed
        )
        .reset_index(drop=True)
    )

    match = (
        reconstructed_sample["cleaned_text"]
        .reset_index(drop=True)
        .equals(
            df_saved_sample["cleaned_text"]
            .reset_index(drop=True)
        )
    )

    print("Seed:", seed, "| Exact match:", match)


# In[ ]:


#Save the verification results
consistency_results = {
    "experiments_verified": 7,
    "identical_vocabulary_size": True,
    "vocabulary_size": 63545,
    "identical_similarity_entries": True,
    "similarity_evaluated_pairs": 283,
    "similarity_coverage_percentage": 80.4,
    "identical_analogy_entries": True,
    "analogy_evaluated_questions": 1698,
    "analogy_coverage_percentage": 23.43,
    "verification_status": "passed"
}

with open(
    results_path / "evaluation_consistency.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(consistency_results, file, indent=4)

print("Evaluation consistency verification saved.")


# In[ ]:


#Save final reproducibility verification

reproducibility_results = {
    "sampling": {
        "verified_seed": 10,
        "sampling_fraction": 0.30,
        "exact_sample_match": True,
        "sampled_articles": 13645,
        "corpus_tokens": 4870715
    },
    "token_compatibility": token_compatibility,
    "evaluation_consistency": {
        "models_verified": 7,
        "identical_similarity_entries": True,
        "identical_analogy_entries": True,
        "similarity_pairs": 283,
        "analogy_questions": 1698
    },
    "error_analysis": error_summary
}

with open(
    results_path / "reproducibility_verification.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        reproducibility_results,
        file,
        indent=4
    )

print("Final reproducibility verification saved.")

