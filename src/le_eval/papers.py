"""Document list, text extraction, stratified sampling and chunk attribution.

Sampling never uses the endpoint: papers are chosen from the local document list only
(spec: testset-construction, "Paper sampling independent of the system").
"""
from __future__ import annotations

import csv
import math
import pathlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass

import pymupdf

PAPER_DIR = pathlib.Path("papers/papers")
CLUSTERS_FILE = pathlib.Path("data/paper_clusters.csv")
_NAME = re.compile(r"^(\d{3}) - (.+)\.pdf$", re.IGNORECASE)


@dataclass(frozen=True)
class Paper:
    number: int
    title: str
    filename: str
    duplicate_of: int | None = None


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def list_papers(paper_dir: str | pathlib.Path = PAPER_DIR) -> list[Paper]:
    """All `NNN - Title.pdf` files, sorted by number; identical titles are flagged as duplicate pairs."""
    raw = []
    for path in pathlib.Path(paper_dir).iterdir():
        match = _NAME.match(path.name)
        if match:
            raw.append((int(match.group(1)), match.group(2).strip(), path.name))
    raw.sort()
    by_title = defaultdict(list)
    for number, title, _ in raw:
        by_title[_norm_title(title)].append(number)
    result = []
    for number, title, filename in raw:
        twins = [n for n in by_title[_norm_title(title)] if n != number]
        result.append(Paper(number, title, filename, twins[0] if twins else None))
    return result


def extract_text(pdf_path: str | pathlib.Path, max_pages: int = 15) -> str:
    """Text of the first `max_pages` pages (PyMuPDF handles non-ASCII filenames)."""
    with pymupdf.open(pathlib.Path(pdf_path)) as doc:
        return "\n".join(doc[i].get_text() for i in range(min(max_pages, doc.page_count)))


def load_clusters(path: str | pathlib.Path = CLUSTERS_FILE) -> dict[int, str]:
    with open(path, encoding="utf-8", newline="") as f:
        return {int(row["number"]): row["cluster"] for row in csv.DictReader(f)}


def _allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation (largest remainder) with at least one paper per cluster."""
    if n < len(sizes):
        raise ValueError(f"n={n} is smaller than the number of clusters ({len(sizes)})")
    total = sum(sizes.values())
    alloc = {c: 1 for c in sizes}
    rest = n - len(sizes)
    shares = {c: rest * sizes[c] / total for c in sizes}
    for c in sizes:
        alloc[c] += math.floor(shares[c])
    leftover = n - sum(alloc.values())
    for c in sorted(sizes, key=lambda c: (shares[c] - math.floor(shares[c]), c), reverse=True)[:leftover]:
        alloc[c] += 1
    return {c: min(alloc[c], sizes[c]) for c in sizes}


def sample_papers(items: list[Paper], clusters: dict[int, str], n: int = 35, seed: int = 42) -> list[Paper]:
    """Stratified random sample over topic clusters with a fixed seed (reproducible)."""
    groups: dict[str, list[Paper]] = defaultdict(list)
    for paper in items:
        groups[clusters[paper.number]].append(paper)
    rng = random.Random(seed)
    alloc = _allocate({c: len(g) for c, g in groups.items()}, n)
    chosen = []
    for cluster in sorted(groups):
        chosen += rng.sample(sorted(groups[cluster], key=lambda p: p.number), alloc[cluster])
    return sorted(chosen, key=lambda p: p.number)


def attribute_chunks(chunks: list[dict], items: list[Paper]) -> tuple[list[int | str], int]:
    """Map each chunk to a paper number via its `source` filename; unmatched -> 'unknown'."""
    by_file = {p.filename: p.number for p in items}
    attributed = [by_file.get(chunk.get("source"), "unknown") for chunk in chunks]
    return attributed, attributed.count("unknown")
