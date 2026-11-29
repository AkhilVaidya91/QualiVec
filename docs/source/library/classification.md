# Classification

{class}`~qualivec.classification.Classifier` is the high-level entry point. It wraps {class}`~qualivec.data.DataLoader`, {class}`~qualivec.embedding.EmbeddingModel` and {class}`~qualivec.matching.SemanticMatcher` into a file-in, file-out pipeline.

```python
from qualivec.classification import Classifier

classifier = Classifier(verbose=True)

# Load the embedding model and matcher
classifier.load_models(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_type="huggingface",  # or "gemini"
    threshold=0.7,
)

# Embed the reference vectors from a CSV
reference_data = classifier.prepare_reference_vectors(
    reference_path="path/to/reference_vectors.csv",
    class_column="class",
    node_column="matching_node",
)

# Classify a corpus CSV (optionally saving the results)
results_df = classifier.classify(
    corpus_path="path/to/corpus.csv",
    reference_data=reference_data,
    sentence_column="sentence",
    output_path="path/to/results.csv",
)

# Evaluate against labeled data, optionally optimizing the threshold first
eval_results = classifier.evaluate_classification(
    labeled_path="path/to/labeled_data.csv",
    reference_data=reference_data,
    sentence_column="sentence",
    label_column="label",
    optimize_threshold=True,
    start=0.5, end=0.9, step=0.01,
)
```

Call `load_models` before the other methods. Otherwise they raise `ValueError`.

You can also pass your own pre-built components: `Classifier(embedding_model=my_model, matcher=my_matcher)`.

See the {class}`API reference <qualivec.classification.Classifier>` for all parameters.
