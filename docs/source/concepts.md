# Core concepts

```{image} _static/images/pipeline.svg
:alt: QualiVec pipeline diagram
:width: 100%
```

Reference vectors
: Semantic anchors that define each class or category. Each one is a representative example text (a *matching node*) labelled with its class. A class can have many reference vectors.

Embedding
: A numerical vector that represents a text and captures its meaning. Texts with similar meanings have similar embeddings. QualiVec can produce embeddings with local HuggingFace models or with the Google Gemini API.

Semantic matching
: The cosine similarity between a text's embedding and every reference vector. The text takes the class of the closest reference vector.

Similarity threshold
: The minimum cosine similarity a match needs to count. Higher values are stricter. When a text's best match falls below the threshold, it is labelled `"Other"`, which is a useful signal for **out-of-domain** texts that may need new reference vectors.

Threshold optimization
: The search across candidate thresholds for the one that maximizes a chosen metric (e.g. macro F1) on a hand-labeled sample.

Bootstrap evaluation
: A statistical method that estimates uncertainty in evaluation metrics by resampling with replacement. It gives confidence intervals around accuracy, precision, recall and F1.

## Typical workflow

1. **Sample** part of your corpus for manual coding ({class}`~qualivec.sampling.Sampler`).
2. **Code** the sample by hand and turn representative texts into reference vectors.
3. **Embed** the reference vectors and the corpus ({class}`~qualivec.embedding.EmbeddingModel`).
4. **Optimize** the similarity threshold on a labeled sample ({class}`~qualivec.optimization.ThresholdOptimizer`).
5. **Classify** the full corpus ({class}`~qualivec.matching.SemanticMatcher` or {class}`~qualivec.classification.Classifier`).
6. **Evaluate** with bootstrap confidence intervals ({class}`~qualivec.evaluation.Evaluator`).
