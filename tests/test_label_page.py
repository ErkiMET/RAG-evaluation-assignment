"""Readable HTML page for the human labelling sheet (task 10.1 helper; no spec scenario, offline)."""
import csv

from le_eval.labelpage import build_page

FIELDS = ["id", "kind", "type", "question", "response", "contexts", "instructions", "human_label"]


def write_sheet(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def row(i, kind, **kw):
    base = {"id": i, "kind": kind, "type": "single_hop", "question": "Q?", "response": "A.",
            "contexts": "chunk one\n---\nchunk two", "instructions": "yes = supported", "human_label": ""}
    return {**base, **kw}


def test_page_contains_every_row_and_choices(tmp_path):
    sheet = tmp_path / "labels.csv"
    write_sheet(sheet, [row("gen-001", "faithfulness"), row("hw-adv-01", "refusal", contexts="")])
    html = build_page(sheet)
    assert "gen-001" in html and "hw-adv-01" in html
    # radio buttons are built by the page's script from this embedded mapping
    assert '"faithfulness": ["yes", "no"]' in html and '"refusal": ["pass", "fail"]' in html


def test_page_escapes_html_in_data(tmp_path):
    sheet = tmp_path / "labels.csv"
    write_sheet(sheet, [row("gen-001", "faithfulness", response="<script>alert(1)</script></script>")])
    html = build_page(sheet)
    assert "<script>alert(1)" not in html


def test_page_shows_no_scores(tmp_path):
    sheet = tmp_path / "labels.csv"
    write_sheet(sheet, [row("gen-001", "faithfulness")])
    assert "score" not in build_page(sheet).lower()


def test_existing_labels_are_kept(tmp_path):
    sheet = tmp_path / "labels.csv"
    write_sheet(sheet, [row("gen-001", "faithfulness", human_label="no")])
    assert '"human_label": "no"' in build_page(sheet)
