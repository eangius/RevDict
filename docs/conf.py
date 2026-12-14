"""Sphinx configuration for the revdict user docs, published to GitHub Pages."""

from importlib.metadata import version as installed_version

project = "revdict"
author = "eangius"
copyright = "eangius, MIT licence"
release = installed_version(project)  # documents the installed package, so docs and code can't drift
version = release

extensions = [
    "sphinx.ext.autodoc",  # API pages from the reST docstrings in library/src
    "sphinx.ext.intersphinx",  # links standard types (e.g. Path) to their own docs
    "sphinx.ext.viewcode",  # "[source]" links next to each documented object
    "myst_parser",  # narrative pages in Markdown, like the rest of the repo
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]
nitpicky = True  # every cross-reference must resolve; with -W a broken one fails the build

autodoc_default_options = {"members": True, "member-order": "bysource"}
autoclass_content = "both"  # constructor parameters are documented on the class itself
autodoc_typehints = "signature"  # types live in signatures; docstrings carry meaning only
intersphinx_mapping = {"python": ("https://docs.python.org/3", None)}

html_theme = "sphinx_rtd_theme"
html_theme_options = {"collapse_navigation": False}  # sidebar shows every page's sections, not just the open one
html_baseurl = "https://eangius.github.io/RevDict/"
