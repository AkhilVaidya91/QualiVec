# Data formats

QualiVec reads plain CSV files. The library and the GUI application use slightly different default column names.

## Library

The library's column names are all configurable through method arguments. These are the defaults:

| File | Loaded with | Required columns |
|------|-------------|------------------|
| Corpus | {meth}`DataLoader.load_corpus <qualivec.data.DataLoader.load_corpus>` | `sentence` |
| Reference vectors | {meth}`DataLoader.load_reference_vectors <qualivec.data.DataLoader.load_reference_vectors>` | `class`, `matching_node` |
| Labeled data | {meth}`DataLoader.load_labeled_data <qualivec.data.DataLoader.load_labeled_data>` | `label` (plus your text column) |

## GUI application

### Reference data

- `tag`: the class/category label
- `sentence`: an example text for that category

| tag      | sentence                           |
|----------|------------------------------------|
| Positive | This is absolutely fantastic!      |
| Negative | This is terrible and disappointing |
| Neutral  | This is okay I guess               |

### Labeled data

- `sentence`: the text to be classified
- `Label`: the true class/category, used for evaluation

| sentence                        | Label    |
|---------------------------------|----------|
| I love this product so much!    | Positive |
| Not very good quality           | Negative |
| Average product nothing special | Neutral  |

:::{note}
A label of `0` in the labeled data is treated as `"Other"`, i.e. text that doesn't belong to any reference class.
:::
