"""Sphinx configuration for the QualiVec documentation."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# -- Project information -----------------------------------------------------

project = "QualiVec"
author = "Akhil Vaidya"
copyright = "2025, Akhil Vaidya"

_init = (ROOT / "src" / "qualivec" / "__init__.py").read_text(encoding="utf-8")
release = re.search(r'__version__\s*=\s*"([^"]+)"', _init).group(1)
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "fieldlist"]
myst_heading_anchors = 3

# Heavy or optional runtime dependencies are mocked so the docs build quickly
# without installing PyTorch, Transformers, etc.
autodoc_mock_imports = [
    "torch",
    "transformers",
    "google",
    "sklearn",
    "matplotlib",
    "seaborn",
    "tqdm",
    "streamlit",
    "plotly",
]
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": False,
    "member-order": "bysource",
}
autodoc_typehints = "description"
autodoc_class_signature = "separated"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_title = f"QualiVec {release}"
html_static_path = ["_static"]
html_logo = "_static/images/logo.svg"
html_favicon = "_static/images/logo.svg"
html_theme_options = {
    "source_repository": "https://github.com/AkhilVaidya91/QualiVec/",
    "source_branch": "main",
    "source_directory": "docs/source/",
    "navigation_with_keys": True,
}
