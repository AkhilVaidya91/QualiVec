# Library guide

The `qualivec` library is built from small, independent components. Each one does a single job and passes plain pandas DataFrames, NumPy arrays and dictionaries between steps, so you can use any subset of them, swap in your own steps, or call them from notebooks and pipelines.

| Component | Module | Purpose |
|-----------|--------|---------|
| {class}`~qualivec.data.DataLoader` | `qualivec.data` | Load and validate corpus, reference and labeled CSVs |
| {class}`~qualivec.sampling.Sampler` | `qualivec.sampling` | Random or stratified samples for manual coding |
| {class}`~qualivec.embedding.EmbeddingModel` | `qualivec.embedding` | Text → vector embeddings (HuggingFace or Gemini) |
| {class}`~qualivec.matching.SemanticMatcher` | `qualivec.matching` | Cosine-similarity matching against reference vectors |
| {class}`~qualivec.classification.Classifier` | `qualivec.classification` | High-level, end-to-end classification pipeline |
| {class}`~qualivec.evaluation.Evaluator` | `qualivec.evaluation` | Metrics, confusion matrices, bootstrap CIs |
| {class}`~qualivec.optimization.ThresholdOptimizer` | `qualivec.optimization` | Find the best similarity threshold |

All classes are also importable from the top-level package:

```python
from qualivec import DataLoader, EmbeddingModel, SemanticMatcher, Classifier
```

Every component takes a `verbose` flag (default `True`) that prints progress messages. Set it to `False` for quiet operation.

```{toctree}
:maxdepth: 1

data
sampling
embedding
matching
classification
evaluation
optimization
```
