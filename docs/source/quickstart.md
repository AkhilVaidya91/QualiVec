# Quick start

This page classifies a corpus with the library in a few lines. If you'd rather not write code, use the {doc}`GUI application <gui>`.

## 1. Prepare two CSV files

**Reference vectors** contain one or more example texts per class (see {doc}`data_formats`):

| class    | matching_node                      |
|----------|------------------------------------|
| Positive | This is absolutely fantastic!      |
| Negative | This is terrible and disappointing |

**Corpus** contains the texts you want to classify, in a `sentence` column.

## 2. Classify

```python
from qualivec.classification import Classifier

# Initialize classifier
classifier = Classifier(verbose=True)

# Load an embedding model and set the similarity threshold
classifier.load_models(model_name="sentence-transformers/all-MiniLM-L6-v2", threshold=0.7)

# Embed the reference vectors
reference_data = classifier.prepare_reference_vectors(
    reference_path="path/to/reference_vectors.csv",
    class_column="class",
    node_column="matching_node",
)

# Classify the corpus
results_df = classifier.classify(
    corpus_path="path/to/corpus.csv",
    reference_data=reference_data,
    sentence_column="sentence",
    output_path="path/to/results.csv",
)

# Distribution of classifications
print(results_df["predicted_class"].value_counts())
```

The result is your corpus with three extra columns: `predicted_class`, `matched_node` (the reference text that matched best) and `similarity_score`.

```{figure} _static/images/distributions.png
:alt: Distribution of predicted classes
:width: 90%

Example distribution of predicted classes.
```

## 3. Next steps

- Choose a better threshold for your data with the {doc}`library/optimization` page.
- Measure accuracy against a hand-labeled sample with the {doc}`library/evaluation` page.
- Build reference vectors from your own corpus with {doc}`library/sampling`.
