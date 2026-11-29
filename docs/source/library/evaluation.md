# Evaluation

{class}`~qualivec.evaluation.Evaluator` compares predicted labels with true labels. It reports accuracy, macro precision/recall/F1, per-class metrics, and a confusion matrix. Bootstrap resampling adds confidence intervals.

```python
from qualivec.evaluation import Evaluator

evaluator = Evaluator(verbose=True)

# Point estimates
results = evaluator.evaluate(
    true_labels=true_labels,
    predicted_labels=predicted_labels,
)

# Bootstrap confidence intervals
bootstrap_results = evaluator.bootstrap_evaluate(
    true_labels=true_labels,
    predicted_labels=predicted_labels,
    n_iterations=1000,
    confidence_levels=[0.9, 0.95, 0.99],
    random_seed=42,
)
lower, upper = bootstrap_results["confidence_intervals"]["f1_macro"][0.95]

# Plots
evaluator.plot_confusion_matrix(
    confusion_matrix=results["confusion_matrix"],
    class_names=results["confusion_matrix_labels"],
)
evaluator.plot_bootstrap_distributions(bootstrap_results)
```

```{figure} ../_static/images/confusion_matrix.png
:alt: Confusion matrix
:width: 70%

Confusion matrix from `plot_confusion_matrix`.
```

## End-to-end example

```python
from qualivec.data import DataLoader
from qualivec.embedding import EmbeddingModel
from qualivec.matching import SemanticMatcher
from qualivec.evaluation import Evaluator

labeled_df = DataLoader().load_labeled_data("labeled_test_set.csv", label_column="true_label")
labeled_embeddings = EmbeddingModel().embed_dataframe(labeled_df, text_column="sentence")

match_results = SemanticMatcher(threshold=0.7).match(labeled_embeddings, reference_data)

results = Evaluator().evaluate(
    true_labels=labeled_df["true_label"].tolist(),
    predicted_labels=match_results["predicted_class"].tolist(),
)
```

See the {class}`API reference <qualivec.evaluation.Evaluator>` for all parameters.
