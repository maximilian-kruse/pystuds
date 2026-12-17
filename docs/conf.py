"""Sphinx configuration for the pystuds documentation."""

import shutil
from importlib import metadata
from pathlib import Path

from sphinx.application import Sphinx

# -- Project information ---------------------------------------------------------------------------
project = "pystuds"
author = "Maximilian Kruse"
copyright = "2026, Maximilian Kruse"
try:
    release = metadata.version("pystuds")
except metadata.PackageNotFoundError:
    release = "unknown"

# -- General configuration -------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_nb",
]
exclude_patterns = ["_build", "_templates", "**.ipynb_checkpoints"]
templates_path = ["_templates"]
default_role = "code"

# -- Markdown pages and notebooks ------------------------------------------------------------------
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3
# The notebook in the repository carries no outputs (nbstripout), so it is executed on build. It is
# also executed by the test suite, which checks its results.
nb_execution_mode = "cache"
nb_execution_timeout = 600
nb_execution_raise_on_error = True

# -- API documentation -----------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
# Types are documented in the docstrings. The annotations carry beartype constraints, which are not
# meant to be rendered.
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_class_signature = "separated"

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True
# Overview sections of module docstrings, listing names with a description
napoleon_custom_sections = [
    ("Classes", "params_style"),
    ("Functions", "params_style"),
    ("Constants", "params_style"),
    ("Type aliases", "params_style"),
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}
intersphinx_timeout = 10

# -- HTML output -----------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "pystuds"
html_static_path = ["_static"]
html_favicon = "images/favicon.svg"
html_css_files = ["custom.css"]
html_theme_options = {
    "logo": {
        "text": "pystuds",
        "image_light": "images/logo-light.svg",
        "image_dark": "images/logo-dark.svg",
    },
    "github_url": "https://github.com/maximilian-kruse/pystuds",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
}


# -- Tutorial notebook -----------------------------------------------------------------------------
def _copy_examples(app: Sphinx) -> None:
    """Copy the example notebook and its study module into the source tree.

    The notebook lives in `examples/`. MyST resolves relative links against the real path of a
    document, which breaks for symlinks that point out of the source tree. A copy keeps the
    notebook next to the study module that it loads, in the documentation and in Jupyter alike.
    """
    source = Path(app.confdir).parent / "examples"
    target = Path(app.confdir) / "tutorials"
    shutil.copytree(
        source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".ipynb_checkpoints")
    )


def setup(app: Sphinx) -> None:
    """Register the copy step of the example notebook."""
    app.connect("builder-inited", _copy_examples)
