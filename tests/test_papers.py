"""Tests for the paper list, sampling (spec: testset-construction) and attribution (spec: system-blackbox-testing)."""
import pymupdf
import pytest

from le_eval import papers
from le_eval.papers import Paper, attribute_chunks, extract_text, list_papers, sample_papers


def make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)


@pytest.fixture
def paper_dir(tmp_path):
    d = tmp_path / "papers"
    d.mkdir()
    for name in ["001 - Attention Is All You Need.pdf", "017 - ReAct Synergizing Reasoning.pdf",
                 "037 - ReAct Synergizing Reasoning.pdf", "105 - Exploring the scientiﬁc method.pdf"]:
        make_pdf(d / name, [f"Text of {name}"])
    (d / "notes.txt").write_text("not a paper")
    return d


def catalogue(n_per_cluster=10, clusters=("a", "b", "c", "d", "e", "f")):
    items, assignment = [], {}
    number = 1
    for cluster in clusters:
        for _ in range(n_per_cluster):
            items.append(Paper(number=number, title=f"Paper {number}", filename=f"{number:03d} - Paper {number}.pdf"))
            assignment[number] = cluster
            number += 1
    return items, assignment


# Document list (task 3.1)
def test_list_papers_parses_number_title_and_duplicates(paper_dir):
    found = list_papers(paper_dir)

    assert [p.number for p in found] == [1, 17, 37, 105]
    assert found[0].title == "Attention Is All You Need"
    by_number = {p.number: p for p in found}
    assert by_number[17].duplicate_of == 37 and by_number[37].duplicate_of == 17
    assert by_number[1].duplicate_of is None


def test_extract_text_handles_non_ascii_filename_and_page_limit(paper_dir, tmp_path):
    text = extract_text(paper_dir / "105 - Exploring the scientiﬁc method.pdf")
    assert "Text of 105" in text

    long_pdf = tmp_path / "long.pdf"
    make_pdf(long_pdf, [f"page {i}" for i in range(1, 6)])
    assert "page 2" in extract_text(long_pdf, max_pages=2)
    assert "page 3" not in extract_text(long_pdf, max_pages=2)


# Requirement: Paper sampling independent of the system
def test_same_seed_same_papers():
    items, assignment = catalogue()

    first = sample_papers(items, assignment, n=20, seed=42)
    second = sample_papers(items, assignment, n=20, seed=42)

    assert [p.number for p in first] == [p.number for p in second]
    assert len(first) == 20


def test_every_cluster_covered():
    items, assignment = catalogue(n_per_cluster=10)
    items += [Paper(number=900 + i, title="x", filename="x.pdf") for i in range(50)]
    assignment.update({900 + i: "a" for i in range(50)})  # one dominant cluster

    sample = sample_papers(items, assignment, n=8, seed=1)

    assert {assignment[p.number] for p in sample} == {"a", "b", "c", "d", "e", "f"}


def test_sampling_uses_no_endpoint_data(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("endpoint unavailable")

    monkeypatch.setattr("le_eval.client.EndpointClient.__init__", unavailable)
    monkeypatch.setattr("le_eval.client.EndpointClient.request", unavailable)
    items, assignment = catalogue()

    assert len(sample_papers(items, assignment, n=12, seed=42)) == 12


# Requirement: Chunk attribution
def test_attribution_by_source_field():
    known = [Paper(number=175, title="WOLF", filename="175 - WOLF.pdf")]

    attributed, unknown = attribute_chunks([{"source": "175 - WOLF.pdf", "text": "..."}], known)

    assert attributed == [175]
    assert unknown == 0


def test_unknown_source():
    known = [Paper(number=175, title="WOLF", filename="175 - WOLF.pdf")]

    attributed, unknown = attribute_chunks([{"source": "Agents_3d_world.pdf"}, {"text": "no source"}], known)

    assert attributed == ["unknown", "unknown"]
    assert unknown == 2


def test_clusters_file_covers_every_paper():
    """Task 3.2: data/paper_clusters.csv assigns exactly one of 6 clusters to every paper in papers/papers."""
    real = list_papers(papers.PAPER_DIR)
    assignment = papers.load_clusters()

    assert len(real) == 183
    assert set(assignment) == {p.number for p in real}
    assert len(set(assignment.values())) == 6
