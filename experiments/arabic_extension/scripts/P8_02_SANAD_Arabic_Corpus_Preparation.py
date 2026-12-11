#!/usr/bin/env python
# coding: utf-8

# # Phase 2 – Arabic Corpus Extension Using SANAD
# 
# ## Objective
# 
# This phase extends the original Word2Vec implementation to an Arabic news corpus using the SANAD dataset.
# 
# The objective is to prepare Arabic textual data, train a new Word2Vec baseline model, and evaluate the impact of window size, vector dimensionality and negative sampling on embedding quality.
# 
# - Project: P8 – Word Embeddings on a New Corpus
# - Dataset: Mouwiya/SANAD
# - Language: Arabic
# - Domain: News articles
# 
# The Arabic model will be trained independently of the English baseline model developed during Phase 1.

# In[ ]:


from google.colab import drive
drive.mount('/content/drive')


# In[ ]:


import os

project_path = "/content/drive/MyDrive/P8_Maryam"

os.makedirs(project_path, exist_ok=True)

get_ipython().run_line_magic('cd', '/content/drive/MyDrive/P8_Maryam')


# In[ ]:


os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("data/evaluation", exist_ok=True)
os.makedirs("scripts", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("logs", exist_ok=True)


# In[ ]:


get_ipython().system('find . -maxdepth 2 -type d')


# **Dataset Acquisition**

# In[ ]:


get_ipython().system('pip -q install datasets')


# In[ ]:


from datasets import load_dataset
from huggingface_hub import HfApi

dataset_id = "Mouwiya/SANAD"

revision = HfApi().dataset_info(dataset_id).sha

dataset = load_dataset(
    dataset_id,
    split="train",
    revision=revision
)

print(dataset)
print("Dataset revision:", revision)


# In[ ]:


print("Number of articles:", len(dataset))
print("Column names:", dataset.column_names)
print("Dataset features:", dataset.features)


# In[ ]:


print("Category:", dataset[0]["label"])

print("\nArticle text:")
print(dataset[0]["text"][:1000])


# In[ ]:


#Convert the dataset into a Pandas DataFrame
import pandas as pd

df = dataset.to_pandas()

print("Dataset shape:", df.shape)

display(df.head())


# In[ ]:


category_counts = df["label"].value_counts()

display(category_counts)


# In[ ]:


import matplotlib.pyplot as plt

category_counts.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("SANAD Article Distribution by Category")
plt.xlabel("News Category")
plt.ylabel("Number of Articles")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "results/sanad_category_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


from pathlib import Path

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

save_path = project_path / "data/raw/sanad"

save_path.parent.mkdir(parents=True, exist_ok=True)

dataset.save_to_disk(str(save_path))

print("SANAD dataset saved to Google Drive.")


# In[ ]:


get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/data/raw/sanad')


# In[ ]:


import json

metadata = {
    "dataset": "Mouwiya/SANAD",
    "revision": revision,
    "source": "https://huggingface.co/datasets/Mouwiya/SANAD",
    "split": "train",
    "articles": len(dataset),
    "columns": dataset.column_names
}

with open(
    project_path / "data/raw/sanad_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("Dataset metadata saved successfully.")


# # **Dataset Quality Assessment**

# In[ ]:


print("Missing values:")
print(df.isnull().sum())


# In[ ]:


empty_articles = (
    df["text"].fillna("").str.strip() == ""
).sum()

print("Empty articles:", empty_articles)


# Duplicate articles may cause certain words and contexts to be overrepresented during Word2Vec training

# In[ ]:


duplicates = df.duplicated(subset=["text"]).sum()

print("Duplicate articles:", duplicates)


# In[ ]:


#Analyze article lengths
#These are preliminary whitespace-based word counts before Arabic preprocessing.

#This is particularly important because the total number of words
#will help us decide whether to train on the entire SANAD dataset or
#select a smaller representative subset to accommodate Colab's CPU resources.

word_counts = df["text"].fillna("").str.split().str.len()

print("Total words:", word_counts.sum())
print("Average words per article:", word_counts.mean())
print("Shortest article:", word_counts.min())
print("Longest article:", word_counts.max())

display(word_counts.describe())


# ## Dataset Cleaning and Quality Assessment
# 
# The selected SANAD dataset contains 45,500 Arabic news articles with approximately 16.8 million whitespace-separated words.
# 
# The initial quality assessment identified no missing values or empty articles. However, 15 duplicate articles were identified.
# 
# Exact duplicate articles are removed to reduce unnecessary repetition and potential overrepresentation of particular word contexts during Word2Vec training.
# 
# Arabic text normalization and tokenization are subsequently applied to prepare the training corpus.

# In[ ]:


#Word2Vec learns from word occurrences and their surrounding contexts.
#Duplicate articles could give certain word relationships disproportionately high importance.

df_clean = df.drop_duplicates(
    subset=["text"],
    keep="first"
).copy()

#We use .copy() to preserve the original dataset without modifying it.

df_clean = df_clean.reset_index(drop=True)

print("Original articles:", len(df))
print("Cleaned articles:", len(df_clean))
print("Removed duplicates:", len(df) - len(df_clean))


# In[ ]:


print("Remaining duplicates:",
      df_clean.duplicated(subset=["text"]).sum())

print("Missing values:")
print(df_clean.isnull().sum())

print("Cleaned dataset shape:", df_clean.shape)


# In[ ]:


clean_word_counts = (
    df_clean["text"].str.split().str.len()
)

print("Articles with fewer than 5 words:",
      (clean_word_counts < 5).sum())

print("Articles with fewer than 10 words:",
      (clean_word_counts < 10).sum())

print("Articles with fewer than 20 words:",
      (clean_word_counts < 20).sum())


# **Compare category distribution before and after cleaning**

# In[ ]:


import pandas as pd

category_comparison = pd.DataFrame({
    "Before Cleaning": df["label"].value_counts(),
    "After Cleaning": df_clean["label"].value_counts()
})

category_comparison["Removed"] = (
    category_comparison["Before Cleaning"]
    - category_comparison["After Cleaning"]
)

display(category_comparison)


# ^ SANAD remains highly balanced across all seven news categories after duplicate removal.

# In[ ]:


#save data quality assessment

from pathlib import Path
import json

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

quality_results = {
    "original_articles": int(len(df)),
    "missing_text": int(df["text"].isnull().sum()),
    "missing_labels": int(df["label"].isnull().sum()),
    "empty_articles": int(
        (df["text"].fillna("").str.strip() == "").sum()
    ),
    "duplicate_articles": int(
        df.duplicated(subset=["text"]).sum()
    ),
    "raw_word_count": int(word_counts.sum()),
    "average_article_length": float(word_counts.mean()),
    "median_article_length": float(word_counts.median()),
    "minimum_article_length": int(word_counts.min()),
    "maximum_article_length": int(word_counts.max()),
    "articles_after_deduplication": int(len(df_clean))
}

results_path = project_path / "results"
results_path.mkdir(parents=True, exist_ok=True)

with open(
    results_path / "dataset_quality.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(quality_results, file, indent=4)

category_comparison.to_csv(
    results_path / "category_comparison.csv"
)

print("Dataset quality results saved successfully.")


# We will retain stop words and avoid stemming because Word2Vec needs surrounding words to learn semantic and grammatical relationships.

# ## Arabic Text Preprocessing
# 
# Arabic text preprocessing is applied to standardize the SANAD news corpus before Word2Vec training.
# 
# The preprocessing pipeline includes diacritic removal, Alef normalization, Tatweel removal, punctuation removal, number removal, whitespace normalization and whitespace-based tokenization.
# 
# Stop words are retained, and stemming and lemmatization are not applied to preserve contextual and grammatical information required for word embedding learning.
# 
# Articles containing fewer than five tokens after preprocessing will be excluded because they provide limited contextual information.

# In[ ]:


import re
import unicodedata

def clean_arabic(text):

    # Standardize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove Arabic diacritics
    text = re.sub(
        r"[\u064B-\u065F\u0670]", "", text
    )

    # Remove Tatweel
    text = text.replace("ـ", "")

    # Normalize Alef
    text = re.sub(r"[أإآٱ]", "ا", text)

    # Keep Arabic letters and whitespace
    text = re.sub(
        r"[^\u0621-\u063A\u0641-\u064A\s]",
        " ",
        text
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ^ We intentionally retain letters such as ة, ى and ي without merging them, to preserve potentially meaningful grammatical distinctions.

# In[ ]:


sample_text = """
أَعْلَنَتْ وزارةُ التَّعليمِ في البحرين،
عن نتائج الامتحانات لعام 2026.
اللــــغة العربية جميلة!
"""

cleaned_sample = clean_arabic(sample_text)

print("Original text:")
print(sample_text)

print("\nCleaned text:")
print(cleaned_sample)

print("\nTokens:")
print(cleaned_sample.split())


# **Test on an actual SANAD article**

# In[ ]:


original_article = df_clean.iloc[0]["text"]

processed_article = clean_arabic(original_article)

print("Original article:")
print(original_article[:1000])

print("\nProcessed article:")
print(processed_article[:1000])


# **Preprocess the entire dataset**

# In[ ]:


df_processed = df_clean.copy()

df_processed["cleaned_text"] = (
    df_processed["text"].apply(clean_arabic)
)

df_processed["token_count"] = (
    df_processed["cleaned_text"]
    .str.split()
    .str.len()
)

print("Preprocessing completed.")

display(df_processed.head())


# **Filter extremely short articles**

# In[ ]:


before_filtering = len(df_processed)

df_processed = df_processed[
    df_processed["token_count"] >= 5
].copy()

df_processed.reset_index(drop=True, inplace=True)

print("Articles before filtering:", before_filtering)
print("Articles after filtering:", len(df_processed))
print("Articles removed:", before_filtering - len(df_processed))


# **Calculate processed corpus statistics**

# In[ ]:


raw_words = int(word_counts.sum())

processed_words = int(
    df_processed["token_count"].sum()
)

print("Original raw words:", raw_words)
print("Processed tokens:", processed_words)
print("Processed articles:", len(df_processed))

print("Average tokens per article:",
      df_processed["token_count"].mean())

print("Token count reduction (%):",
      round((raw_words - processed_words)
            / raw_words * 100, 2))

display(df_processed["token_count"].describe())


# In[ ]:


from pathlib import Path

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

processed_path = project_path / "data/processed"

processed_path.mkdir(parents=True, exist_ok=True)

df_processed.to_parquet(
    processed_path / "sanad_processed.parquet",
    index=False
)

print("Processed dataset saved successfully.")


# In[ ]:


from pathlib import Path
import json

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

results_path = project_path / "results"
results_path.mkdir(parents=True, exist_ok=True)

preprocessing_stats = {
    "original_articles": int(len(df)),
    "duplicates_removed": int(len(df) - len(df_clean)),
    "short_articles_removed": int(
        len(df_clean) - len(df_processed)
    ),
    "processed_articles": int(len(df_processed)),
    "original_words": int(word_counts.sum()),
    "processed_tokens": int(
        df_processed["token_count"].sum()
    ),
    "average_tokens_per_article": float(
        df_processed["token_count"].mean()
    ),
    "minimum_tokens": int(
        df_processed["token_count"].min()
    ),
    "maximum_tokens": int(
        df_processed["token_count"].max()
    ),
    "token_reduction_percentage": round(
        (word_counts.sum() -
         df_processed["token_count"].sum())
        / word_counts.sum() * 100, 2
    )
}

with open(
    results_path / "preprocessing_statistics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(preprocessing_stats, file, indent=4)

print("Preprocessing statistics saved successfully.")


# In[ ]:


from pathlib import Path
import pandas as pd
import json

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

processed_path = project_path / "data/processed"
results_path = project_path / "results"

df_processed = pd.read_parquet(
    processed_path / "sanad_processed.parquet"
)

print("Processed articles:", len(df_processed))
print("Processed tokens:",
      df_processed["token_count"].sum())


# In[ ]:


from google.colab import drive
drive.mount('/content/drive')


# In[ ]:


from pathlib import Path
import pandas as pd
import json
import os

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

processed_path = project_path / "data/processed"
results_path = project_path / "results"

os.chdir(project_path)

df_processed = pd.read_parquet(
    processed_path / "sanad_processed.parquet"
)

print("Working directory:", os.getcwd())
print("Processed articles:", len(df_processed))
print("Processed tokens:",
      df_processed["token_count"].sum())


# ## Representative Corpus Sampling
# 
# To accommodate CPU-only computational constraints, 30% of the processed SANAD articles are selected using stratified random sampling across the seven news categories.
# 
# A fixed random seed of 10 is used to ensure ***reproducibility***. The same sampled corpus will be used across all Word2Vec hyperparameter experiments to ensure a controlled and fair comparison.
# 
# The category labels are used only during sampling and are excluded from Word2Vec training.

# In[ ]:


RANDOM_SEED = 10
SAMPLE_FRACTION = 0.30

df_sampled = (
    df_processed
    .groupby("label", group_keys=False)
    .sample(
        frac=SAMPLE_FRACTION,
        random_state=RANDOM_SEED
    )
)

# Shuffle the selected articles
df_sampled = df_sampled.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

print("Sampling completed.")
print("Selected articles:", len(df_sampled))
print("Selected tokens:",
      df_sampled["token_count"].sum())

display(df_sampled.head())


# In[ ]:


sampling_comparison = pd.DataFrame({
    "Full Dataset":
        df_processed["label"].value_counts(),

    "Sampled Dataset":
        df_sampled["label"].value_counts()
})

sampling_comparison["Selected (%)"] = (
    sampling_comparison["Sampled Dataset"]
    / sampling_comparison["Full Dataset"] * 100
).round(2)

display(sampling_comparison)


# In[ ]:


#Calculate sampled corpus statistics
print("Full processed articles:",
      len(df_processed))

print("Sampled articles:",
      len(df_sampled))

print("Full processed tokens:",
      df_processed["token_count"].sum())

print("Sampled tokens:",
      df_sampled["token_count"].sum())

print("Average tokens per sampled article:",
      df_sampled["token_count"].mean())

print("Token percentage retained:",
      round(
          df_sampled["token_count"].sum()
          / df_processed["token_count"].sum()
          * 100, 2
      ))


# In[ ]:


sample_path = (
    processed_path / "sanad_sampled.parquet"
)

df_sampled.to_parquet(
    sample_path,
    index=False
)

sampling_comparison.to_csv(
    results_path / "sampling_comparison.csv"
)

print("Sampled dataset saved successfully.")
print("Location:", sample_path)


# In[ ]:


get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/data/processed/')

get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/results/')


# ## Word2Vec Training Corpus Preparation
# 
# Following stratified random sampling, the selected SANAD subset contains 13,645 articles and 4,870,715 tokens, representing 29.94% of the processed corpus tokens.
# 
# The sampled dataset is converted into a UTF-8 encoded plain-text file compatible with the original Word2Vec C implementation.
# 
# Only the preprocessed Arabic text is included. Classification labels and article metadata are excluded. Each article is written on a separate line to preserve article boundaries.
# 
# The same training corpus will be used for all hyperparameter experiments to ensure a controlled comparison.

# In[ ]:


from pathlib import Path
import pandas as pd

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

processed_path = project_path / "data/processed"
results_path = project_path / "results"

df_sampled = pd.read_parquet(
    processed_path / "sanad_sampled.parquet"
)

print("Sampled articles:", len(df_sampled))

print("Sampled tokens:",
      df_sampled["token_count"].sum())


# In[ ]:


corpus_path = processed_path / "sanad_corpus.txt"

with open(corpus_path, "w", encoding="utf-8") as file:

    for article in df_sampled["cleaned_text"]:
        file.write(article.strip() + "\n")

print("Training corpus created successfully.")
print("Location:", corpus_path)


# In[ ]:


get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/data/processed/sanad_corpus.txt')

get_ipython().system('wc -l /content/drive/MyDrive/P8_Maryam/data/processed/sanad_corpus.txt')

get_ipython().system('wc -w /content/drive/MyDrive/P8_Maryam/data/processed/sanad_corpus.txt')


# In[ ]:


with open(corpus_path, "r", encoding="utf-8") as file:
    print(file.read(1000))


# In[ ]:


import hashlib

corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

print("Corpus SHA256:", corpus_hash)


# In[ ]:


import json

results_path.mkdir(parents=True, exist_ok=True)

corpus_config = {
    "dataset": "Mouwiya/SANAD",
    "sampling_method": "Stratified random sampling",
    "sampling_fraction": 0.30,
    "sampling_seed": 10,
    "full_processed_articles": 45484,
    "full_processed_tokens": 16269697,
    "sampled_articles": int(len(df_sampled)),
    "sampled_tokens": int(
        df_sampled["token_count"].sum()
    ),
    "categories": int(
        df_sampled["label"].nunique()
    ),
    "encoding": "UTF-8",
    "corpus_file": "sanad_corpus.txt",
    "corpus_size_bytes": corpus_path.stat().st_size,
    "corpus_sha256": corpus_hash
}

with open(
    results_path / "corpus_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(corpus_config, file, indent=4)

print("Corpus configuration saved successfully.")


# In[ ]:


with open(corpus_path, "r", encoding="utf-8") as file:
    print(file.read(1000))


# In[ ]:


import hashlib

corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

print("Corpus SHA256:", corpus_hash)


# In[ ]:


from pathlib import Path
import json

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

results_path = project_path / "results"
results_path.mkdir(parents=True, exist_ok=True)

corpus_config = {
    "dataset": "Mouwiya/SANAD",
    "sampling_method": "Stratified random sampling",
    "sampling_fraction": 0.30,
    "sampling_seed": 10,
    "full_processed_articles": 45484,
    "full_processed_tokens": 16269697,
    "sampled_articles": int(len(df_sampled)),
    "sampled_tokens": int(
        df_sampled["token_count"].sum()
    ),
    "categories": int(
        df_sampled["label"].nunique()
    ),
    "encoding": "UTF-8",
    "corpus_file": "sanad_corpus.txt",
    "corpus_size_bytes": corpus_path.stat().st_size,
    "corpus_sha256": corpus_hash
}

with open(
    results_path / "corpus_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(corpus_config, file, indent=4)

print("Corpus configuration saved successfully.")


# In[ ]:


get_ipython().system('cat /content/drive/MyDrive/P8_Maryam/results/corpus_config.json')


# ## Vocabulary Analysis
# 
# Vocabulary analysis is performed on the sampled SANAD corpus to examine *word frequency*, *vocabulary diversity* and *rare words* before Word2Vec training.
# 
# A minimum word frequency threshold of five is selected to reduce the influence of infrequent words and computational requirements.
# 
# The percentage of retained vocabulary and token occurrences is calculated to assess the potential impact of vocabulary filtering on embedding coverage.

# In[ ]:


from pathlib import Path
from collections import Counter
import pandas as pd

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

corpus_path = (
    project_path / "data/processed/sanad_corpus.txt"
)

results_path = project_path / "results"

word_frequency = Counter()

with open(corpus_path, "r", encoding="utf-8") as file:
    for line in file:
        word_frequency.update(line.split())

print("Total tokens:", sum(word_frequency.values()))
print("Unique words:", len(word_frequency))


# In[ ]:


top_words = pd.DataFrame(
    word_frequency.most_common(20),
    columns=["Word", "Frequency"]
)

display(top_words)


# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.bar(
    range(1, 21),
    top_words["Frequency"]
)

plt.title("Top 20 Most Frequent Words in SANAD")
plt.xlabel("Word Frequency Rank")
plt.ylabel("Frequency")
plt.xticks(range(1, 21))
plt.tight_layout()

plt.savefig(
    results_path / "top_20_word_frequencies.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# In[ ]:


rare_words = sum(
    1 for count in word_frequency.values()
    if count == 1
)

below_min_count = sum(
    1 for count in word_frequency.values()
    if count < 5
)

retained_vocabulary = sum(
    1 for count in word_frequency.values()
    if count >= 5
)

print("Total unique words:", len(word_frequency))

print("Words appearing only once:", rare_words)

print("Words appearing fewer than 5 times:",
      below_min_count)

print("Words appearing at least 5 times:",
      retained_vocabulary)

print("Vocabulary retained (%):",
      round(
          retained_vocabulary
          / len(word_frequency) * 100, 2
      ))


# In[ ]:


total_tokens = sum(word_frequency.values())

retained_tokens = sum(
    count for count in word_frequency.values()
    if count >= 5
)

excluded_tokens = total_tokens - retained_tokens

print("Total tokens:", total_tokens)
print("Retained tokens:", retained_tokens)
print("Excluded tokens:", excluded_tokens)

print("Token coverage (%):",
      round(
          retained_tokens / total_tokens * 100,
          2
      ))


# In[ ]:


import json
import hashlib

corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

vocabulary_stats = {
    "total_tokens": int(total_tokens),
    "unique_words": int(len(word_frequency)),
    "words_appearing_once": int(rare_words),
    "words_below_min_count": int(below_min_count),
    "minimum_word_count": 5,
    "expected_retained_vocabulary": int(
        retained_vocabulary
    ),
    "vocabulary_retained_percentage": round(
        retained_vocabulary
        / len(word_frequency) * 100, 2
    ),
    "retained_tokens": int(retained_tokens),
    "excluded_tokens": int(excluded_tokens),
    "token_coverage_percentage": round(
        retained_tokens / total_tokens * 100, 2
    ),
    "corpus_sha256": corpus_hash
}

results_path.mkdir(parents=True, exist_ok=True)

with open(
    results_path / "vocabulary_statistics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(vocabulary_stats, file, indent=4)

top_words.to_csv(
    results_path / "top_20_words.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Vocabulary statistics saved successfully.")


# In[ ]:


get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/results/')


# In[ ]:


from pathlib import Path

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

evaluation_path = project_path / "data/evaluation"

evaluation_path.mkdir(
    parents=True,
    exist_ok=True
)

print("Evaluation directory:", evaluation_path)


# In[ ]:


get_ipython().system('git clone https://github.com/siabar/Multilingual_Wordpairs.git /content/word_similarity_benchmark')


# In[ ]:


get_ipython().system("find /content/word_similarity_benchmark -type f | grep -v '/.git/'")


# In[ ]:


get_ipython().system('git clone https://github.com/AzzahAllahim/ArabicWordEmbedding.git /content/arabic_analogy_benchmark')


# In[ ]:


get_ipython().system('find "/content/arabic_analogy_benchmark/Analogy Test" -type f')


# In[ ]:


get_ipython().system('git -C /content/word_similarity_benchmark rev-parse HEAD')

get_ipython().system('git -C /content/arabic_analogy_benchmark rev-parse HEAD')


# In[ ]:


get_ipython().system('head -30 "/content/arabic_analogy_benchmark/Analogy Test/questions-words.txt"')


# In[ ]:


get_ipython().system('grep "^:" "/content/arabic_analogy_benchmark/Analogy Test/questions-words.txt"')


# In[ ]:


#Count the analogy questions
from pathlib import Path

analogy_source = Path(
    "/content/arabic_analogy_benchmark/Analogy Test/questions-words.txt"
)

with open(analogy_source, encoding="utf-8-sig") as file:
    lines = [
        line.strip()
        for line in file
        if line.strip()
    ]

categories = [
    line for line in lines
    if line.startswith(":")
]

questions = [
    line for line in lines
    if not line.startswith(":")
]

print("Total categories:", len(categories))
print("Total questions:", len(questions))

print("Questions containing exactly four words:",
      sum(len(q.split()) == 4 for q in questions))

print("Questions with unexpected format:",
      sum(len(q.split()) != 4 for q in questions))


# In[ ]:


get_ipython().system('head -100 "/content/arabic_analogy_benchmark/Analogy Test/Analogy Test.py"')


# In[ ]:


get_ipython().system("find /content/word_similarity_benchmark -type f | grep -v '/.git/'")


# In[ ]:


from pathlib import Path
import shutil

project_path = Path(
    "/content/drive/MyDrive/P8_Maryam"
)

evaluation_path = project_path / "data/evaluation"
raw_evaluation_path = evaluation_path / "raw"

raw_evaluation_path.mkdir(
    parents=True,
    exist_ok=True
)

shutil.copy2(
    analogy_source,
    raw_evaluation_path / "arabic_analogy_original.txt"
)

print("Original analogy benchmark saved successfully.")


# In[ ]:


get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/data/evaluation/raw/')


# In[ ]:


import json

benchmark_metadata = {
    "word_similarity": {
        "repository": "https://github.com/siabar/Multilingual_Wordpairs",
        "commit": "c16e559f64d7c8447c415092ea66c25917b5b81c"
    },
    "word_analogy": {
        "repository": "https://github.com/AzzahAllahim/ArabicWordEmbedding",
        "commit": "0ee9b7e3486c7fcba04a6a7ec582a4a53a2579e9",
        "original_file": "Analogy Test/questions-words.txt",
        "total_questions": len(questions),
        "total_categories": len(categories)
    }
}

with open(
    evaluation_path / "benchmark_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(benchmark_metadata, file, indent=4)

print("Benchmark metadata saved successfully.")


# In[ ]:


get_ipython().system('mountpoint /content/drive')
get_ipython().system('ls -lh /content/drive/')
get_ipython().system('ls -lh /content/drive/MyDrive/')
get_ipython().system('ls -lh /content/drive/MyDrive/P8_Maryam/')


# In[ ]:


from google.colab import drive

drive.mount('/content/gdrive')


# In[ ]:


from pathlib import Path
import pandas as pd
import json
import shutil
import os

project_path = Path(
    "/content/gdrive/MyDrive/P8_Maryam"
)

evaluation_path = project_path / "data/evaluation"
raw_evaluation_path = evaluation_path / "raw"
processed_path = project_path / "data/processed"
results_path = project_path / "results"

corpus_path = processed_path / "sanad_corpus.txt"

print("Drive mounted:",
      os.path.ismount("/content/gdrive"))

print("Project exists:", project_path.exists())

print("Training corpus exists:",
      corpus_path.exists())

print("Benchmark metadata exists:",
      (evaluation_path / "benchmark_metadata.json").exists())


# In[ ]:


get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/data/processed/')

get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/data/evaluation/')

get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/results/')


# In[ ]:


import hashlib

corpus_hash = hashlib.sha256(
    corpus_path.read_bytes()
).hexdigest()

print("Corpus SHA256:", corpus_hash)


# In[ ]:


from pathlib import Path
import subprocess

similarity_repo = Path(
    "/content/word_similarity_benchmark"
)

if not similarity_repo.exists():
    subprocess.run([
        "git", "clone",
        "https://github.com/siabar/Multilingual_Wordpairs.git",
        str(similarity_repo)
    ], check=True)

subprocess.run([
    "git", "-C", str(similarity_repo),
    "checkout",
    "c16e559f64d7c8447c415092ea66c25917b5b81c"
], check=True)


# In[ ]:


get_ipython().system("find /content/word_similarity_benchmark -type f | grep -v '/.git/'")


# In[ ]:


get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/data/evaluation/raw/')


# In[ ]:


from pathlib import Path
import shutil

project_path = Path(
    "/content/gdrive/MyDrive/P8_Maryam"
)

evaluation_path = project_path / "data/evaluation"
raw_evaluation_path = evaluation_path / "raw"

similarity_source = Path(
    "/content/word_similarity_benchmark/"
    "Gold_Standards/ar-ws353.dataset"
)

similarity_file = (
    raw_evaluation_path / "arabic_wordsim353_original.dataset"
)

shutil.copy2(similarity_source, similarity_file)

print("Arabic WordSim-353 saved successfully.")


# In[ ]:


with open(similarity_file, encoding="utf-8-sig") as file:
    for i in range(15):
        print(repr(file.readline()))


# In[ ]:


analogy_file = (
    raw_evaluation_path / "arabic_analogy_original.txt"
)

with open(analogy_file, encoding="utf-8-sig") as file:
    for i in range(15):
        print(repr(file.readline()))


# In[ ]:


get_ipython().system('ls -lh /content/gdrive/MyDrive/P8_Maryam/data/evaluation/raw/')


# In[ ]:


import re
import unicodedata

def clean_arabic(text):

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(
        r"https?://\S+|www\.\S+", " ", text
    )

    text = re.sub(
        r"[\u064B-\u065F\u0670]", "", text
    )

    text = text.replace("ـ", "")

    text = re.sub(r"[أإآٱ]", "ا", text)

    text = re.sub(
        r"[^\u0621-\u063A\u0641-\u064A\s]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# In[ ]:


print(clean_arabic("أخبار"))
print(clean_arabic("إلى"))
print(clean_arabic("مُعَلِّم"))


# In[ ]:


from collections import Counter

corpus_path = (
    project_path / "data/processed/sanad_corpus.txt"
)

word_frequency = Counter()

with open(corpus_path, encoding="utf-8") as file:
    for line in file:
        word_frequency.update(line.split())

training_vocabulary = {
    word
    for word, count in word_frequency.items()
    if count >= 5
}

print("Total tokens:", sum(word_frequency.values()))
print("Unique words:", len(word_frequency))
print("Expected training vocabulary:",
      len(training_vocabulary))


# In[ ]:


import pandas as pd

similarity_file = (
    raw_evaluation_path /
    "arabic_wordsim353_original.dataset"
)

df_similarity = pd.read_csv(
    similarity_file,
    sep=";",
    encoding="utf-8-sig"
)

# Remove the empty column created by trailing semicolons
df_similarity = df_similarity.loc[
    :, ~df_similarity.columns.str.startswith("Unnamed")
]

print("Original word pairs:", len(df_similarity))
print("Columns:", df_similarity.columns.tolist())

display(df_similarity.head(10))


# In[ ]:


df_similarity_clean = df_similarity.copy()

df_similarity_clean["word1_normalized"] = (
    df_similarity_clean["word1"].apply(clean_arabic)
)

df_similarity_clean["word2_normalized"] = (
    df_similarity_clean["word2"].apply(clean_arabic)
)

display(df_similarity_clean.head(10))


# In[ ]:


valid_pairs = (
    df_similarity_clean["word1_normalized"]
    .str.split().str.len().eq(1)
    &
    df_similarity_clean["word2_normalized"]
    .str.split().str.len().eq(1)
    &
    (
        df_similarity_clean["word1_normalized"]
        != df_similarity_clean["word2_normalized"]
    )
)

df_similarity_valid = (
    df_similarity_clean[valid_pairs].copy()
)

print("Original word pairs:",
      len(df_similarity_clean))

print("Valid word pairs:",
      len(df_similarity_valid))

print("Invalid pairs excluded:",
      len(df_similarity_clean)
      - len(df_similarity_valid))


# In[ ]:


df_similarity_valid["in_vocabulary"] = (
    df_similarity_valid["word1_normalized"]
    .isin(training_vocabulary)
    &
    df_similarity_valid["word2_normalized"]
    .isin(training_vocabulary)
)

covered_pairs = int(
    df_similarity_valid["in_vocabulary"].sum()
)

total_pairs = len(df_similarity_valid)

similarity_coverage = (
    covered_pairs / total_pairs * 100
)

print("Valid word pairs:", total_pairs)
print("Covered word pairs:", covered_pairs)
print("Uncovered word pairs:",
      total_pairs - covered_pairs)

print("Expected similarity coverage (%):",
      round(similarity_coverage, 2))


# In[ ]:


analogy_file = (
    raw_evaluation_path /
    "arabic_analogy_original.txt"
)

analogy_records = []

current_category = None
original_questions = 0
invalid_questions = 0

with open(analogy_file, encoding="utf-8-sig") as file:

    for line in file:

        line = line.strip()

        if not line:
            continue

        if line.startswith(":"):
            current_category = line[1:].strip()
            continue

        original_questions += 1

        words = line.split()

        # Each analogy must contain exactly four words
        if len(words) != 4:
            invalid_questions += 1
            continue

        normalized_words = [
            clean_arabic(word)
            for word in words
        ]

        if any(
            len(word.split()) != 1
            for word in normalized_words
        ):
            invalid_questions += 1
            continue

        # Exclude questions with collapsed word identities
        if len(set(normalized_words)) != 4:
            invalid_questions += 1
            continue

        analogy_records.append({
            "category": current_category,
            "word1": normalized_words[0],
            "word2": normalized_words[1],
            "word3": normalized_words[2],
            "word4": normalized_words[3]
        })

df_analogy = pd.DataFrame(analogy_records)

print("Original analogy questions:",
      original_questions)

print("Valid analogy questions:",
      len(df_analogy))

print("Invalid questions excluded:",
      invalid_questions)

display(df_analogy.head(10))


# In[ ]:


analogy_columns = [
    "word1", "word2", "word3", "word4"
]

df_analogy["in_vocabulary"] = (
    df_analogy[analogy_columns]
    .isin(training_vocabulary)
    .all(axis=1)
)

covered_analogies = int(
    df_analogy["in_vocabulary"].sum()
)

total_analogies = len(df_analogy)

analogy_coverage = (
    covered_analogies / total_analogies * 100
)

print("Valid analogy questions:",
      total_analogies)

print("Covered analogy questions:",
      covered_analogies)

print("Uncovered analogy questions:",
      total_analogies - covered_analogies)

print("Expected analogy coverage (%):",
      round(analogy_coverage, 2))


# In[ ]:


analogy_category_stats = (
    df_analogy.groupby("category")
    .agg(
        total_questions=("in_vocabulary", "size"),
        covered_questions=("in_vocabulary", "sum")
    )
)

analogy_category_stats["coverage_percentage"] = (
    analogy_category_stats["covered_questions"]
    / analogy_category_stats["total_questions"]
    * 100
).round(2)

display(analogy_category_stats)


# In[ ]:


prepared_path = evaluation_path / "prepared"

prepared_path.mkdir(
    parents=True,
    exist_ok=True
)

df_similarity_valid.to_csv(
    prepared_path / "arabic_wordsim353_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)

df_analogy.to_csv(
    prepared_path / "arabic_analogy_normalized.csv",
    index=False,
    encoding="utf-8-sig"
)

analogy_category_stats.to_csv(
    results_path / "analogy_category_coverage.csv"
)

print("Prepared benchmarks saved successfully.")


# In[ ]:


import json

benchmark_stats = {
    "similarity": {
        "original_pairs": int(len(df_similarity)),
        "valid_pairs": int(total_pairs),
        "invalid_pairs": int(
            len(df_similarity) - total_pairs
        ),
        "covered_pairs": covered_pairs,
        "expected_coverage_percentage": round(
            similarity_coverage, 2
        )
    },
    "analogy": {
        "original_questions": original_questions,
        "valid_questions": int(total_analogies),
        "invalid_questions": invalid_questions,
        "covered_questions": covered_analogies,
        "expected_coverage_percentage": round(
            analogy_coverage, 2
        )
    }
}

with open(
    results_path / "benchmark_statistics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(benchmark_stats, file, indent=4)

print("Benchmark statistics saved successfully.")

