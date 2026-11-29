# Threshold optimization

The similarity threshold decides how strict matching is. {class}`~qualivec.optimization.ThresholdOptimizer` sweeps a range of thresholds over a labeled sample and picks the one that maximizes your chosen metric. With bootstrapping enabled, it also gives a confidence interval at each threshold.

```python
from qualivec.optimization import ThresholdOptimizer
from qualivec.matching import SemanticMatcher

optimizer = ThresholdOptimizer(verbose=True)

optimization_results = optimizer.optimize(
    query_embeddings=labeled_embeddings,
    reference_data=reference_data,
    true_labels=true_labels,
    start=0.5,
    end=0.9,
    step=0.01,
    metric="f1_macro",     # or "accuracy", "precision_macro", "recall_macro"
    bootstrap=True,
    n_bootstrap=100,
    confidence_level=0.95,
)

# Metric curves across thresholds
optimizer.plot_optimization_results(
    results=optimization_results,
    metrics=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
)

# How the class distribution shifts with the threshold
optimizer.plot_class_distribution(results=optimization_results, top_n=10)

# Use the optimal threshold
matcher = SemanticMatcher(threshold=optimization_results["optimal_threshold"])
```

```{figure} ../_static/images/optim.png
:alt: Threshold optimization curves
:width: 100%

Metric curves across thresholds, shown in the GUI application.
```

See the {class}`API reference <qualivec.optimization.ThresholdOptimizer>` for all parameters.
