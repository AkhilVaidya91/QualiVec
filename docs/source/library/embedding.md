# Embedding

{class}`~qualivec.embedding.EmbeddingModel` turns texts into vectors. It supports two back ends:

- **HuggingFace** (default): any `AutoModel` checkpoint, such as `sentence-transformers/all-MiniLM-L6-v2`. It runs locally on CPU or GPU, using mean pooling.
- **Gemini**: Google's embedding API (e.g. `gemini-embedding-001`). Requires the `GOOGLE_API_KEY` environment variable. Texts are sent in batches of 100.

```python
from qualivec.embedding import EmbeddingModel

model = EmbeddingModel(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_type="huggingface",
    device=None,      # auto-selects CUDA if available, otherwise CPU
    cache_dir=None,
    verbose=True,
)

# A list of texts
embeddings = model.embed_texts(["This is a sample text", "Another example"], batch_size=32)

# A DataFrame column
embeddings = model.embed_dataframe(df, text_column="sentence", batch_size=32)

# Reference vectors -> dict used by SemanticMatcher
reference_data = model.embed_reference_vectors(
    df=reference_df,
    class_column="class",
    node_column="matching_node",
    batch_size=32,
)
```

`embed_reference_vectors` returns a dictionary with the keys `embeddings`, `classes`, `nodes` and `class_to_idx`. This is the `reference_data` object the other components expect.

:::{important}
Always embed the reference vectors and the corpus with the **same** model. Embeddings from different models aren't comparable.
:::

See the {class}`API reference <qualivec.embedding.EmbeddingModel>` for all parameters.
