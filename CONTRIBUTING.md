# Contributing to QualiVec

Thanks for your interest in improving QualiVec! Contributions of all kinds are welcome: bug reports, documentation fixes, new features, and tests.

By participating in this project you agree to follow our [Code of Conduct](https://github.com/AkhilVaidya91/QualiVec/blob/main/CODE_OF_CONDUCT.md).

## Project layout

QualiVec is a Python package with two parts:

| Path | What it is |
| ---- | ---------- |
| `src/qualivec/` | The **library**: modular components (`DataLoader`, `EmbeddingModel`, `SemanticMatcher`, `Classifier`, `Evaluator`, `ThresholdOptimizer`, `Sampler`) |
| `app/` | The **GUI application**: a simple Streamlit app built on top of the library |
| `tests/` | Unit tests, one file per library module (`test_<module>.py`) |
| `docs/` | Sphinx documentation, published to GitHub Pages |
| `examples/` | Runnable example scripts |

## Setting up a development environment

You need Python 3.12 or newer.

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/AkhilVaidya91/QualiVec.git
cd QualiVec
uv sync --extra dev --extra docs
```

With pip:

```bash
git clone https://github.com/AkhilVaidya91/QualiVec.git
cd QualiVec
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,docs]"
```

> **Tip:** If you don't have a GPU, install the much smaller CPU-only build of PyTorch first:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

## Running the tests

```bash
pytest
```

The tests are small and fast. They use synthetic data and never download models or call external APIs, so please keep new tests that way. When you add a feature to a module, add tests for it to the matching `tests/test_<module>.py` file.

## Building the documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -W -b html docs/source docs/build/html
```

Then open `docs/build/html/index.html` in your browser. On Windows you can also run `docs\make.bat html`, and on macOS/Linux `make -C docs html`.

The API reference is generated from docstrings, so write docstrings for any public class or method in the [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) already used in the codebase:

```python
def match(self, query_embeddings: np.ndarray, threshold: float = 0.7) -> pd.DataFrame:
    """Match query embeddings against reference vectors.

    Args:
        query_embeddings: Embeddings of the query texts.
        threshold: Cosine similarity threshold.

    Returns:
        DataFrame with matching results.
    """
```

## Running the GUI application

```bash
cd app
python run_demo.py
```

Then open <http://localhost:8501>.

## Submitting changes

1. **Open an issue first** for anything larger than a small fix, so we can agree on the approach.
2. Fork the repository and create a branch from `main`, e.g. `feature/gemini-batching` or `fix/sampler-seed`.
3. Make your changes, adding tests and documentation where relevant.
4. Make sure `pytest` passes and the docs build without warnings.
5. Write clear commit messages. Prefixes like `feat:`, `fix:`, and `docs:` are encouraged.
6. Open a pull request against `main` that describes what changed and why, and links the related issue.

CI runs the test suite and a docs build on every pull request.

## Reporting bugs and requesting features

Use [GitHub Issues](https://github.com/AkhilVaidya91/QualiVec/issues). For bugs, please include:

- What you did (a minimal code snippet or the GUI steps)
- What you expected and what actually happened (including the full traceback)
- Your OS, Python version, and QualiVec version (`python -c "import qualivec; print(qualivec.__version__)"`)

**Security issues** should not be reported publicly. See [SECURITY.md](https://github.com/AkhilVaidya91/QualiVec/blob/main/SECURITY.md).

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](https://github.com/AkhilVaidya91/QualiVec/blob/main/LICENSE).
