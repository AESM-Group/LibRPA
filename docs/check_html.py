"""Check the rendered manual after a full HTML build."""

import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup


def check_sidebar(root, index):
    groups = index.select("#pst-primary-sidebar details[open] > summary .caption-text")
    missing = {"User Guide", "Tutorials"} - {g.get_text(strip=True) for g in groups}
    if missing:
        raise SystemExit(f"Sidebar groups not open on load: {sorted(missing)}")

    # The inline script restores the position saved by the theme on the previous page.
    key = r"""\s*["']sidebar-scroll-top["']"""
    read_key = re.compile(r"sessionStorage\.getItem\(" + key)
    write_key = re.compile(r"sessionStorage\.setItem\(" + key)
    restore = index.find("script", string=read_key)
    if not restore or "pst-primary-sidebar" not in restore.text or "scrollTop" not in restore.text:
        raise SystemExit("Missing sidebar scroll restoration in index.html")

    for script in index.select('script[src^="_static/"]'):
        source = root / script["src"].split("?")[0]
        if write_key.search(source.read_text(encoding="utf-8")):
            return
    raise SystemExit("The theme no longer saves the sidebar position under sidebar-scroll-top")


def check_numbering(root, index):
    # Use the published chapter order, independently of Sphinx's numbering tables.
    chapters = index.select('#pst-primary-sidebar .toctree-l1 > a[href^="theory/"]')
    kinds = {
        "equation": ('article div.math[id^="equation-"]', ".eqno"),
        "figure": ("article figure[id]", ".caption-number"),
    }
    seen = set()
    for chapter, link in enumerate(chapters, 1):
        path = root / link["href"]
        page = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for kind, (selector, label) in kinds.items():
            for i, item in enumerate(page.select(selector), 1):
                seen.add(kind)
                number = item.select_one(label)
                text = number.get_text(strip=True) if number else ""
                expected = f"{chapter}.{i}"
                if re.findall(r"\d+(?:\.\d+)*", text) != [expected]:
                    raise SystemExit(
                        f"{path}#{item['id']}: expected {kind} {expected}, got {text!r}"
                    )
    for kind in kinds.keys() - seen:
        raise SystemExit(f"No numbered {kind}s found in the Theory chapters")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    index = BeautifulSoup((root / "index.html").read_text(encoding="utf-8"), "html.parser")
    check_sidebar(root, index)
    check_numbering(root, index)
