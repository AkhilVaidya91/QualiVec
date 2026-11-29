# QualiVec

**QualiVec** is a Python package for scalable qualitative content analysis using Large Language Model (LLM) embeddings. It contains two parts: a **library** of modular components you can use from Python, and a **simple GUI application** for running the whole workflow from your browser.

## A library for modular use

`qualivec` is a library of small, independent components: data loading, sampling, embedding, semantic matching, classification, evaluation and threshold optimization. Use the high-level {class}`~qualivec.classification.Classifier` for a few-line pipeline, or combine the individual pieces in your own scripts, notebooks and research code.

```python
from qualivec.classification import Classifier

classifier = Classifier()
classifier.load_models(model_name="sentence-transformers/all-MiniLM-L6-v2", threshold=0.7)
reference_data = classifier.prepare_reference_vectors("reference_vectors.csv")
results = classifier.classify("corpus.csv", reference_data)
```

## A simple GUI application

The package also ships a **Streamlit web app** that runs the full workflow (upload data, choose a model, optimize the threshold, evaluate) without writing any code. See {doc}`gui`.

```{image} _static/images/data_upload.png
:alt: The QualiVec GUI data upload page
:width: 100%
```

## How it works

QualiVec skips keyword matching and manual coding of entire datasets. Instead, it embeds texts as vectors and assigns each text the class of the most semantically similar **reference vector**, provided the similarity clears a tunable threshold. Texts below the threshold are labelled `"Other"`.

```{image} _static/images/pipeline.svg
:alt: QualiVec pipeline: reference data and corpus are embedded, matched by cosine similarity, and thresholded; a labeled sample tunes the threshold.
:width: 100%
```

## Key features

- LLM-based embeddings from HuggingFace models or the Google Gemini API
- Semantic similarity assessment with cosine similarity
- Deductive and inductive coding support
- Reference vector creation from labeled corpora
- Large-scale document classification
- Domain-agnostic and model-flexible design
- Bootstrap evaluation with confidence intervals
- Threshold optimization for classification performance

```{toctree}
:maxdepth: 2
:caption: Getting started
:hidden:

installation
quickstart
concepts
data_formats
```

```{toctree}
:maxdepth: 2
:caption: Library guide
:hidden:

library/index
```

```{toctree}
:maxdepth: 2
:caption: GUI application
:hidden:

gui
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

api
best_practices
```

```{toctree}
:maxdepth: 1
:caption: Project
:hidden:

contributing
code_of_conduct
security
license
GitHub repository <https://github.com/AkhilVaidya91/QualiVec>
```
