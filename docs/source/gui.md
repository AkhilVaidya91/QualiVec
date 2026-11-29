# GUI application

QualiVec includes a simple **Streamlit** web application, built on the library, that walks you through the complete qualitative content analysis workflow in the browser. It's a good way to try QualiVec on your own data before scripting it, and it lets collaborators who don't write Python use QualiVec too.

## Launching the app

From a clone of the repository (after {doc}`installation`):

```bash
cd app
python run_demo.py
```

Then open <http://localhost:8501>. To run the app without a local Python environment, use the [Docker image](installation.md#docker-gui-application):

```bash
docker build -t qualivec .
docker run --rm -p 8501:8501 qualivec
```

The sidebar lets you move between the app's pages: **Home → Data Upload → Configuration → Classification → Results**.

## 1. Data upload

Upload two CSV files: the **reference data** (`tag`, `sentence`) and the **labeled data** (`sentence`, `Label`). The app validates the columns, shows previews and basic statistics, and converts them to the format the library expects. See {doc}`data_formats` for details.

```{image} _static/images/data_upload.png
:alt: Data upload page
:width: 100%
```

## 2. Configuration

Choose the embedding model and the threshold settings:

- **Model type**: *HuggingFace* (runs locally, no limits) or *Gemini* (requires `GOOGLE_API_KEY`; the free tier is rate-limited).
- **Model**: e.g. `sentence-transformers/all-MiniLM-L6-v2`, `all-mpnet-base-v2`, or `gemini-embedding-001`.
- **Initial threshold**: the starting cosine-similarity cut-off (default `0.7`).
- **Threshold optimization**: the start/end range, step size, and metric to optimize (`f1_macro`, `accuracy`, `precision_macro`, `recall_macro`).

Click **Initialize Models** to load the model.

```{image} _static/images/config.png
:alt: Configuration page
:width: 100%
```

## 3. Classification

Run the classification with live progress updates. If optimization is enabled, the app sweeps the threshold range and plots how each metric changes, highlighting the optimal threshold.

```{image} _static/images/optim.png
:alt: Threshold optimization results
:width: 100%
```

## 4. Results

Review the detailed evaluation: overall and per-class metrics, the confusion matrix, bootstrap confidence intervals, and sample predictions. You can download the classification results and metrics as CSV.

```{image} _static/images/bootstrap.png
:alt: Results dashboard with bootstrap confidence intervals
:width: 100%
```

## From GUI to code

Every step in the app maps to a library component, so you can reproduce a GUI session in a script:

| GUI step | Library component |
|----------|-------------------|
| Data upload | {class}`~qualivec.data.DataLoader` |
| Model selection | {class}`~qualivec.embedding.EmbeddingModel` / {meth}`Classifier.load_models <qualivec.classification.Classifier.load_models>` |
| Threshold optimization | {class}`~qualivec.optimization.ThresholdOptimizer` |
| Classification | {class}`~qualivec.matching.SemanticMatcher` |
| Results & bootstrap | {class}`~qualivec.evaluation.Evaluator` |
