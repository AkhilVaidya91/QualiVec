# Sampling

{class}`~qualivec.sampling.Sampler` draws random or stratified samples from a corpus, for example to hand-code a subset as reference vectors or as an evaluation set. It adds an empty label column (default `Label`) ready for annotation.

```python
from qualivec.sampling import Sampler

sampler = Sampler(verbose=True)

# Random sampling: an int is a row count, a float is a fraction
random_sample = sampler.sample(
    df=corpus_df,
    sampling_type="random",
    sample_size=100,
    seed=42,
)

# Stratified sampling keeps the proportions of a column
stratified_sample = sampler.sample(
    df=results_df,
    sampling_type="stratified",
    sample_size=0.1,  # 10% of corpus
    stratify_column="predicted_class",
    seed=42,
)

random_sample.to_csv("random_sample_for_coding.csv", index=False)
```

## Building reference vectors from a sample

```python
from qualivec.sampling import Sampler
from qualivec.data import DataLoader
from qualivec.embedding import EmbeddingModel

# 1. Sample data for manual coding
sample_df = Sampler().sample(corpus_df, sampling_type="stratified",
                             sample_size=0.05, stratify_column="document_type")
sample_df.to_csv("sample_for_coding.csv", index=False)

# 2. ...code the sample by hand, then load it back
coded_df = DataLoader().load_labeled_data("coded_sample.csv", label_column="coded_class")

# 3. Embed the coded texts as reference vectors
reference_data = EmbeddingModel().embed_reference_vectors(
    df=coded_df, class_column="coded_class", node_column="sentence"
)

# 4. Save for reuse
import pickle
with open("reference_data.pkl", "wb") as f:
    pickle.dump(reference_data, f)
```

See the {class}`API reference <qualivec.sampling.Sampler>` for all parameters.
