"""Publish navigation pages and adapt their links without editing source docs.

Markdown tree processing leaves fenced/inline code and examples intact. Source
links to repository-only docs and tracked files point to GitHub. Local-only
targets are labelled and explained in the reproduction guide.
"""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from xml.etree.ElementTree import Element, SubElement

from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from mkdocs.structure.files import Files
from mkdocs.utils import is_markdown_file

REPO = "https://github.com/RenormalizationTech/tuneLLM"


def digest(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def document_hashes(docs):
    return {p.relative_to(docs).as_posix(): digest(p) for p in sorted(docs.rglob("*"))
            if p.is_file() and is_markdown_file(p.name)}


def navigation_paths(entries):
    for entry in entries:
        if isinstance(entry, str):
            yield entry
        else:
            for destination in entry.values():
                if isinstance(destination, list):
                    yield from navigation_paths(destination)
                else:
                    yield destination


@dataclass
class Context:
    root: Path
    docs: Path
    tracked: set
    published: frozenset[str]
    source: Path | None = None
    hashes: dict = field(default_factory=dict)
    rewritten: int = 0
    local_only: int = 0


def link_target(url, context, *, image=False):
    """Return (build URL, local-only flag), preserving queries/fragments."""
    parsed = urlsplit(url)
    if not parsed.path: return url, False
    # Current-branch GitHub docs references can use the rendered pages.
    prefix = REPO+"/blob/main/docs/"
    if url.startswith(prefix):
        if parsed.fragment.startswith("L") and parsed.fragment[1:2].isdigit(): return url, False
        target = (context.docs/unquote(parsed.path.split("/blob/main/docs/", 1)[1])).resolve()
    elif parsed.scheme or parsed.netloc:
        return url, False
    else:
        target = (context.source.parent/unquote(parsed.path)).resolve()
    if target.is_file() and target.is_relative_to(context.docs):
        source_uri = target.relative_to(context.docs).as_posix()
        if not is_markdown_file(source_uri) or source_uri in context.published:
            relative = os.path.relpath(target, context.source.parent).replace(os.sep, "/")
            return urlunsplit(("", "", relative, parsed.query, parsed.fragment)), False
    if target.is_relative_to(context.root):
        relative = target.relative_to(context.root).as_posix()
        if relative in context.tracked and target.is_file():
            base = "https://raw.githubusercontent.com/RenormalizationTech/tuneLLM/main/" if image else REPO+"/blob/main/"
            return base+quote(relative, safe="/")+("?"+parsed.query if parsed.query else "")+("#"+parsed.fragment if parsed.fragment else ""), False
    explanation = os.path.relpath(context.docs/"reproduce.md", context.source.parent).replace(os.sep, "/")
    return explanation+"#local-only-references", True


class SiteLinks(Treeprocessor):
    def __init__(self, md, context): super().__init__(md); self.context = context

    def run(self, root):
        for node in root.iter():
            attr = "href" if node.tag == "a" else "src" if node.tag == "img" else None
            if attr is None or not node.get(attr): continue
            original = node.get(attr)
            target, local_only = link_target(original, self.context, image=node.tag == "img")
            if local_only and node.tag == "img":
                # No request for a missing image; keep its label and local status.
                node.tag = "a"; node.attrib.pop("src", None)
                node.text = node.attrib.pop("alt", "Local image")
                attr = "href"
            node.set(attr, target)
            if local_only:
                node.set("title", "Local-only or unavailable source reference: "+original)
                SubElement(node, "span", {"class": "local-only-reference"}).text = " (local only)"
                self.context.local_only += 1
            if target != original: self.context.rewritten += 1
        # Scroll the wrapper, preserving the table's native display/semantics.
        table_number = 0
        for parent in list(root.iter()):
            for index, child in enumerate(list(parent)):
                if child.tag != "table": continue
                table_number += 1
                wrapper = Element("div", {"class": "table-scroll", "role": "region",
                    "tabindex": "0", "aria-label": f"Data table {table_number}"})
                parent.remove(child); wrapper.append(child); parent.insert(index, wrapper)


class SiteLinksExtension(Extension):
    def __init__(self, context): self.context = context; super().__init__()
    def extendMarkdown(self, md): md.treeprocessors.register(SiteLinks(md, self.context), "portfolio_links", 15)


CONTEXT = None


def on_config(config):
    global CONTEXT
    root = Path(config.config_file_path).resolve().parent; docs = Path(config.docs_dir).resolve()
    result = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    CONTEXT = Context(root, docs, set(result.stdout.decode().split("\0")),
                      published=frozenset(navigation_paths(config.nav)),
                      hashes=document_hashes(docs))
    config.markdown_extensions.append(SiteLinksExtension(CONTEXT))
    return config


def on_files(files, config):
    return Files(file for file in files
                 if not file.is_documentation_page() or file.src_uri in CONTEXT.published)


def on_page_markdown(markdown, page, config, files):
    CONTEXT.source = Path(page.file.abs_src_path).resolve()
    return markdown


def on_post_build(config):
    if document_hashes(CONTEXT.docs) != CONTEXT.hashes: raise RuntimeError("Markdown source bytes changed during site build")
    published_hashes = {name: digest for name, digest in CONTEXT.hashes.items()
                        if name in CONTEXT.published}
    record = {"document_count": len(published_hashes), "source_sha256": published_hashes,
              "rewritten_links": CONTEXT.rewritten, "labelled_local_references": CONTEXT.local_only,
              "source_bytes_preserved": True}
    Path(config.site_dir, "docs-build.json").write_text(json.dumps(record, indent=2)+"\n")
