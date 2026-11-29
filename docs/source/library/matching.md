# Semantic matching

{class}`~qualivec.matching.SemanticMatcher` compares query embeddings with reference vectors using cosine similarity. Each query gets the class of its most similar reference vector, or `"Other"` if the best similarity is below the threshold.

```python
from qualivec.matching import SemanticMatcher

matcher = SemanticMatcher(threshold=0.7, verbose=True)

# Match embeddings -> DataFrame with predicted_class, matched_node, similarity_score
match_results = matcher.match(
    query_embeddings=query_embeddings,
    reference_data=reference_data,
    return_similarities=False,  # True adds a column with every similarity score
)

# Match and join the results back onto the original corpus
classified_df = matcher.classify_corpus(
    corpus_embeddings=corpus_embeddings,
    reference_data=reference_data,
    corpus_df=corpus_df,
)
```

The threshold must be between `0` and `1`. Use {doc}`optimization` to choose it from data instead of guessing.

See the {class}`API reference <qualivec.matching.SemanticMatcher>` for all parameters.
