# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import re
import sys
from copy import copy
from dataclasses import dataclass
from docutils import nodes
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pybtex.plugin import register_plugin
from pybtex.style.formatting.alpha import Style as AlphaStyle
from pybtex.style.labels import BaseLabelStyle
from sphinx import addnodes
from sphinxcontrib.bibtex.citation_target import parse_citation_targets
from sphinxcontrib.bibtex.domain import BibtexDomain
from sphinxcontrib.bibtex.plugin import register_plugin as register_bibtex_plugin
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.basic_super import (
    BasicSuperParentheticalReferenceStyle,
    BasicSuperTextualReferenceStyle,
)
from sphinxcontrib.bibtex.style.referencing.label import LabelReferenceStyle
sys.path.insert(0, os.path.abspath('.'))


# -- Project information -----------------------------------------------------

project = 'LibRPA'
copyright = '2024, LibRPA authors'
html_show_copyright = False
author = 'LibRPA authors'

# -- General configuration ---------------------------------------------------
master_doc = "index"
# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']
extensions = ['.rst', '.md']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store',
                    "README.md", "*/README.md",]


# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    # Sphinx's own extensions
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    # External stuff
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.doxylink",
    "sphinxcontrib.bibtex",
]


class SourceOrderBibtexDomain(BibtexDomain):
    def resolve_xref(self, env, fromdocname, builder, typ, target, node, contnode):
        # sphinxcontrib-bibtex formats references in self.citations order.
        # Give this group its own ordering without changing the bibliography.
        domain = self
        if "," in target:
            groups = {t.key: [] for t in parse_citation_targets(target)}
            for citation in self.citations:
                if citation.key in groups:
                    groups[citation.key].append(citation)
            citations = [c for group in groups.values() for c in group]
            domain = copy(self)
            domain.data = dict(self.data, citations=citations)
        return BibtexDomain.resolve_xref(
            domain, env, fromdocname, builder, typ, target, node, contnode
        )


class BibKeyLabels(BaseLabelStyle):
    def format_labels(self, sorted_entries):
        return (entry.key for entry in sorted_entries)


class LibRPAStyle(AlphaStyle):
    default_label_style = "librpa"


@dataclass
class LibRPAReferenceStyle(LabelReferenceStyle):
    def __post_init__(self):
        super().__post_init__()
        self.role_style["p"] = BasicSuperParentheticalReferenceStyle(
            bracket=BracketStyle(sep=",")
        )
        self.role_style["t"] = BasicSuperTextualReferenceStyle(
            bracket=self.bracket_textual, person=self.person
        )


register_plugin("pybtex.style.labels", "librpa", BibKeyLabels)
register_plugin("pybtex.style.formatting", "librpa", LibRPAStyle)
register_bibtex_plugin(
    "sphinxcontrib.bibtex.style.referencing", "librpa", LibRPAReferenceStyle
)
bibtex_default_style = "librpa"
bibtex_reference_style = "librpa"
bibtex_bibfiles = ["references.bib"]

# -- Options for Doxylink -------------------------------------------------
doxygen_build_dir = "doxygen/librpa"
# Resolve the tag file independently of the directory running sphinx-build.
doxygen_tagfile = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), doxygen_build_dir, "html", "tagfile.xml"
)
doxylink = {
    "librpa": (doxygen_tagfile, f"{doxygen_build_dir}/html"),
}

# -- Options for MyST output -------------------------------------------------
# Register automatic anchors for all Markdown heading levels (H1-H6).
myst_heading_anchors = 6
# Making Sphinx Support Markdown Math Formulas
myst_enable_extensions = [
    "dollarmath",  # Enable $ symbol for inline math
    "amsmath",     # Enable $$ symbol for display math
    "tasklist",    # Enable check list
    "attrs_inline",  # Enable inline attributes
    "colon_fence",   # Figure captions
]

numfig = True
math_numfig = False

# -- Options for todo extension -------------------------------------------------
# todo_include_todos = True

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'sphinx_rtd_theme'
html_theme = 'sphinx_book_theme'
# options for sphinx_book_theme
html_theme_options = {
  "show_toc_level": 1,
  "show_navbar_depth": 0,
}

html_title = "LibRPA Documentation"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = [
    "custom.css",
]
html_js_files = [
    "open-dropdown.js",
    "toc-follow.js",
]

# Configure MathJax
mathjax3_config = {
    'tex': {
        'inlineMath': [['$', '$'], ['\\(', '\\)']],
        'displayMath': [['$$', '$$'], ['\\[', '\\]']],
    }
}


def separate_display_math(text):
    """Let a display equation follow prose without a blank line in Markdown."""
    if "$$" not in text:
        return text

    lines = text.splitlines(keepends=True)

    # Let $$ interrupt a paragraph in this block-only pass. The dollar math
    # plugin then finds the opening lines, skipping code and closing delimiters.
    def math_start(state, start, end, silent):
        return silent and lines[start].lstrip().startswith("$$")

    parser = MarkdownIt("commonmark").disable("inline").use(dollarmath_plugin)
    parser.block.ruler.before("paragraph", "math_start", math_start, {"alt": ["paragraph"]})
    for token in parser.parse(text):
        if token.type in ("math_block", "math_block_label"):
            start = token.map[0]
            if start and lines[start - 1].strip():
                lines[start] = "\n" + lines[start]
    return "".join(lines)


def prepare_markdown(app, docname, source):
    if str(app.env.doc2path(docname)).endswith(".md"):
        source[0] = separate_display_math(source[0])


def mark_math_continuations(app, doctree):
    """Mark display equations followed by prose on the very next source line."""
    for math in doctree.findall(nodes.math_block):
        if math.line is None or not str(math.source).endswith(".md"):
            continue
        following = math.next_node(descend=False, siblings=True)
        if not isinstance(following, nodes.paragraph) or following.source != math.source:
            continue

        # MyST retains the newlines between the opening and closing $$.
        closing_line = math.line + math.rawsource.count("\n")
        if following.line == closing_line + 1:
            math["classes"].append("math-continued")


def add_changelog_heading_ids(app, relative_path, parent_docname, content):
    """Give each release and its subsections stable, version-specific anchors."""
    if parent_docname != 'changelog' or str(relative_path) != '../CHANGELOG.md':
        return

    release_id = None
    lines = []
    for line in content[0].splitlines(keepends=True):
        release = re.match(r'^## \[([^\]]+)\]', line)
        subsection = re.match(r'^### (.+)', line)
        if release:
            version = release.group(1)
            release_id = nodes.make_id('v' + version) if version != 'Unreleased' else 'unreleased'
            lines.append(f'{{#{release_id}}}\n')
        elif subsection and release_id:
            section_id = nodes.make_id(subsection.group(1))
            lines.append(f'{{#{release_id}-{section_id}}}\n')
        lines.append(line)
    content[0] = ''.join(lines)


def number_tutorial_figures(app, builder):
    """Start figure numbering at 1 on each HTML tutorial page."""
    if builder.name != 'html':
        return

    for docname, numbers in builder.env.toc_fignumbers.items():
        if docname.startswith('tutorial/') and 'figure' in numbers:
            numbers['figure'] = {
                figure_id: (i,) for i, figure_id in enumerate(numbers['figure'], start=1)
            }


def collect_theory_numbers(app, env):
    """Rebuild Theory pages when equation or figure numbers change."""
    if app.builder.name != 'html':
        return []

    numbers = {}
    for tree in env.tocs[app.config.root_doc].findall(addnodes.toctree):
        if tree.get('caption') != 'Theory':
            continue
        for section, docname in enumerate(tree['includefiles'], start=1):
            numbers[docname] = {
                kind: {label: (section, i) for i, label in enumerate(labels, start=1)}
                for kind, labels in env.toc_fignumbers.get(docname, {}).items()
                if kind in ('displaymath', 'figure')
            }

    previous = getattr(env, 'theory_numbers', {})
    env.theory_numbers = numbers
    if numbers != previous:
        return (numbers.keys() | previous.keys()) & env.found_docs
    return []


def apply_theory_numbers(app, builder):
    """Use the same numbers for equations, figures and their references."""
    if builder.name != 'html':
        return

    # Enable the shared numbering table only while writing HTML. Keep the
    # original per-page equation numbering outside the Theory toctree.
    builder.config.math_numfig = True
    for docname, numbers in builder.env.toc_fignumbers.items():
        if docname in builder.env.theory_numbers:
            numbers.update(builder.env.theory_numbers[docname])
        elif 'displaymath' in numbers:
            numbers['displaymath'] = {
                label: (i,) for i, label in enumerate(numbers['displaymath'], start=1)
            }


def enable_bibliography_math(app, pagename, templatename, context, doctree):
    # Sphinx cannot detect inline TeX in titles supplied by BibTeX.
    if pagename == "theory/references":
        context["has_maths_elements"] = True


def set_sidebar_defaults(app, pagename, templatename, context, doctree):
    """Render the default groups open so the active group stays in place on load."""
    generate = context.get("generate_toctree_html")
    if generate is None:
        return

    def generate_toctree_html(kind, *args, **kwargs):
        tree = generate(kind, *args, **kwargs)
        if kind == "sidebar":
            for group in tree.select(".toctree-l0 > details"):
                caption = group.select_one("summary .caption-text")
                if caption and caption.get_text(strip=True) in ("User Guide", "Tutorials"):
                    group["open"] = None
        return tree

    context["generate_toctree_html"] = generate_toctree_html


def setup(app):
    app.add_domain(SourceOrderBibtexDomain, override=True)
    app.connect("source-read", prepare_markdown)
    app.connect("doctree-read", mark_math_continuations)
    app.connect("html-page-context", enable_bibliography_math, priority=400)
    # The theme installs generate_toctree_html at the default priority (500).
    app.connect("html-page-context", set_sidebar_defaults, priority=501)
    app.connect('include-read', add_changelog_heading_ids)
    # Sphinx collects equations and figures in toctree order at priority 500.
    app.connect('env-get-updated', collect_theory_numbers, priority=501)
    app.connect('write-started', apply_theory_numbers)
    app.connect('write-started', number_tutorial_figures)
