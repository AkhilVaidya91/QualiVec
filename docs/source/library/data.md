# Data loading

{class}`~qualivec.data.DataLoader` loads CSV files and checks they have the required columns, failing early with a clear error if they don't.

```python
from qualivec.data import DataLoader

data_loader = DataLoader(verbose=True)

# Load corpus
corpus_df = data_loader.load_corpus(
    filepath="path/to/corpus.csv",
    sentence_column="sentence",
)

# Load reference vectors
reference_df = data_loader.load_reference_vectors(
    filepath="path/to/reference_vectors.csv",
    class_column="class",
    node_column="matching_node",
)

# Load labeled data for evaluation
labeled_df = data_loader.load_labeled_data(
    filepath="path/to/labeled_data.csv",
    label_column="label",
)

# Check every label in the labeled data has a reference class
data_loader.validate_labels(labeled_df, reference_df)

# Save results
data_loader.save_dataframe(df=results_df, filepath="path/to/output.csv")
```

The `load_*` methods raise `FileNotFoundError` if the file is missing and `ValueError` if a required column is absent.

See the {class}`API reference <qualivec.data.DataLoader>` for all parameters.
