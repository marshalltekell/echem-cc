"""Sphinx configuration."""

from importlib.metadata import version as _version

project = "echem-cc"
author = "Marshall Tekell"
release = _version("echem-cc")
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

autodoc_member_order = "bysource"
napoleon_google_docstring = False

exclude_patterns = ["_build"]
html_theme = "sphinx_rtd_theme"
