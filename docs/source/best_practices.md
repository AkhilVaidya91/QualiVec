# Best practices

1. **Reference vector quality.** The quality of your reference vectors has a large effect on classification performance. Make them representative of their class and distinct from the other classes. Several examples per class usually beat a single one.

2. **Model selection.** Larger models generally capture meaning better but are slower. For simple tasks, a small model such as MiniLM may be enough.

3. **Threshold tuning.** Always optimize the similarity threshold for your specific dataset and task with {class}`~qualivec.optimization.ThresholdOptimizer`.

4. **Evaluation.** Use bootstrap evaluation to get confidence intervals around your metrics, especially on small datasets.

5. **Class imbalance.** Watch for class imbalance in your data. Consider stratified sampling when building evaluation sets.

6. **Preprocessing.** Clean and preprocess your text before embedding it.

7. **Out-of-domain detection.** Texts labelled `"Other"` (below the threshold) point to content your reference vectors don't cover. Review them to find new classes or missing reference examples.

8. **Reproducibility.** Pass `seed` / `random_seed` to sampling and bootstrap functions, and save your `reference_data` (e.g. with `pickle`) so results can be reproduced.
