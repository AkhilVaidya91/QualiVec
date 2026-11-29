# Installation

QualiVec requires **Python 3.12 or newer**. Installing the package gives you both the library (`import qualivec`) and the dependencies for the GUI application.

## Install from GitHub

```bash
pip install git+https://github.com/AkhilVaidya91/QualiVec.git
```

:::{tip}
QualiVec depends on PyTorch. On a machine without a GPU, install the much smaller CPU-only build of PyTorch **first**:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install git+https://github.com/AkhilVaidya91/QualiVec.git
```
:::

## Development install

Clone the repository and install it in editable mode. You can include the optional extras for tests (`dev`) and documentation (`docs`):

```bash
git clone https://github.com/AkhilVaidya91/QualiVec.git
cd QualiVec
pip install -e ".[dev,docs]"
```

Or, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev --extra docs
```

## Docker (GUI application)

The repository includes a `Dockerfile` that packages the GUI application:

```bash
docker build -t qualivec .
docker run --rm -p 8501:8501 qualivec
```

Then open <http://localhost:8501>.

## Optional: Gemini embeddings

To use Google Gemini embedding models instead of local HuggingFace models, set your API key as an environment variable:

```bash
# macOS / Linux
export GOOGLE_API_KEY="your-key"

# Windows (PowerShell)
$env:GOOGLE_API_KEY = "your-key"
```

## Verify the installation

```bash
python -c "import qualivec; print(qualivec.__version__)"
```
