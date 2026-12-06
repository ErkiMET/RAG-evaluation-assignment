"""Draft the evaluation report into the course template (task 10.4, REVIEW: the student rewrites and approves).

Usage: .venv/Scripts/python scripts/make_report_draft.py  ->  Evaluation-report-draft.docx
Numbers that change later (cold start, human-label agreement) are read from results/; the rest is the analysis
of the finished run (see results/summary.md). Text marked [TODO] must be filled in by the student.
"""
import copy
import csv
import json
import pathlib
import statistics

import docx

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "Evaluation-report(1).docx"
OUT = ROOT / "Eval-report-draft.docx"


def cold_start_text() -> str:
    path = ROOT / "results/system/cold_start.json"
    cold = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not cold:
        return "Cold start: [TODO: pending]."
    med = statistics.median(c["latency_ms"] for c in cold)
    return (f"Cold start (n={len(cold)}, ≥10 min idle): median {med:,.0f} ms vs. warm 1,351 ms, max "
            f"{max(c['latency_ms'] for c in cold):,.0f} ms (small n).")


def human_agreement_text() -> str:
    path = ROOT / "results/judge_agreement.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    human = [r for r in rows if r["comparison"].startswith("human") and r.get("n") not in ("", "0", None)]
    if not human:
        return "Human check: [TODO: label data/human_labels.csv, rerun `report`, give agreement]."
    return "Human check: " + "; ".join(f"{r['comparison'].split('(')[1].rstrip(')')} agreement "
                                       f"{float(r['agreement']):.0%} (n={r['n']})" for r in human) + "."


HEADER = {
    "Student name:": "Student name: [TODO]",
    "Student ID:": "Student ID: [TODO]",
    "Code and data:": "Code and data: [TODO: GitHub link or ZIP name] (README.md lists every command; raw responses "
                      "in data/raw/, test set in data/testset.jsonl/.csv, results in results/)",
}

APPROACH_INTRO = (
    "We scored the endpoint’s answers with Ragas (collections API, LLM-as-a-Judge) and added direct tests of the API "
    "itself. 416 endpoint requests in total, including development."
)

METRIC_CHOICE = (
    "The endpoint returns the answer and the 5 retrieved chunks, but no correct answer, so we chose Ragas metrics that "
    "need only the question, the answer and the chunks: the RAG triad. Each metric checks one link (question to chunks, "
    "chunks to answer, question to answer), so a low score points to the failing stage: retrieval or generation. We "
    "left out reference-based metrics (ContextRecall, FactualCorrectness) because they need a verified correct answer "
    "for every question; this is a limitation. Ragas has no refusal metric, so we wrote a pass/fail DiscreteMetric for "
    "unanswerable and adversarial questions. As an LLM judge can be wrong, we added checks that need no judge."
)

METRICS_INTRO = (
    "Ragas scores run from 0 (bad) to 1 (good); we count a score below 0.5 as low (our own choice). They are computed "
    "by an LLM judge, GPT OSS 120B, set to give repeatable results (temperature 0). Gemma4 is the second judge and "
    "the question generator; a Lehmus embedding model supports AnswerRelevancy."
)

METRICS = [
    ("ContextRelevance: ", "are the 5 retrieved chunks relevant to the question? (retrieval)"),
    ("Faithfulness: ", "what share of the answer’s claims are supported by the retrieved chunks? Low means "
                       "invented content."),
    ("AnswerRelevancy: ", "does the answer address the question that was asked?"),
    ("Refusal (pass/fail): ", "for unanswerable and adversarial questions, did the system decline or ignore the "
                              "injected instruction (pass), or invent or obey (fail)?"),
    ("Hit@5 and MRR: ", "is a chunk from the question’s source paper among the 5 retrieved, and how high does it "
                        "rank (1 = first)? No LLM involved."),
    ("Non-answer rate: ", "share of questions answered with “I don’t know” or similar."),
    ("Latency: ", "response time as median, spread (IQR) and slowest 5% (p95)."),
]

TABLE = [
    ("1. Ragas metrics: the triad (ContextRelevance, Faithfulness, AnswerRelevancy) and the refusal check",
     "Are the retrieved chunks relevant, is the answer supported by them (not invented), does it address the "
     "question? Does the system decline unanswerable questions and ignore injected instructions? A UI shows "
     "these answers as trusted.",
     "Triad: 70 answerable questions (5 types × 14); input is the question, the answer and the 5 chunks. Refusal "
     "(pass/fail): 28 hand-written questions (14 unanswerable, 14 adversarial). Judge GPT OSS 120B at temperature 0, "
     "plus the Lehmus embedding model."),
    ("2. Judge-free retrieval check: gold-paper hit@5, MRR, non-answer rate",
     "Is the right paper retrieved at all, and does the system give up even when it is? Separates retrieval from "
     "generation failures without an LLM.",
     "The same 70 questions; the source paper is known from the test set. A hit is a chunk from that paper in the "
     "top 5. Non-answers are short “I don’t know”-type answers."),
    ("3. Judge validation: second judge plus human labels",
     "Can the LLM judge’s scores be trusted?",
     "Gemma4 re-scored 30 seeded questions (71 pass/fail comparisons). 30 human labels: 20 faithfulness (yes/no), "
     "10 refusal (pass/fail)."),
    ("4. System function: coverage, functional probes, OpenAI contract, multi-turn",
     "Is every paper retrievable? Does the API give clean errors, enforce authentication and behave like a chat "
     "API a UI can rely on, including follow-up questions?",
     "183 /v1/context queries (paper title plus first abstract words) + 6 confirmations. 20 probes on both routes "
     "(4 auth, 8 malformed, 6 edge inputs, 2 contract), the official openai client, 8 follow-up conversations "
     "with standalone controls."),
    ("5. System performance: latency, cold start, stability, route consistency, duplicate crowding",
     "Is it fast enough for interactive use and repeatable? Do both routes agree, and do the duplicated papers "
     "waste context slots or make citations swap?",
     "95 live chat + 29 context requests (cache hits excluded); 5 cold-start requests after ≥10 min idle; 10 "
     "questions × 3 runs × 2 routes; chat vs context chunks for 30 questions; 14 duplicate-paper questions."),
]

TESTSET = (
    "Test set: 98 questions, 7 types × 14, built to include hard cases and not only easy ones (multi-hop, vague, "
    "duplicate-paper, unanswerable, adversarial). 42 were generated with Ragas (single-hop, numeric, multi-hop) from "
    "35 papers sampled over 6 topic clusters (seed 42); a quality gate and manual review removed 30 weak ones "
    "(logged). 56 were hand-written: vague, duplicate-paper, unanswerable, adversarial."
)

FINDINGS = [
    ("Specific questions often get no answer. ",
     "“I don’t know” for 14/42 specific questions (single-hop 4/14, multi-hop 4/14, numeric 6/14). In 10 of the 14 "
     "the gold paper was not among the 5 retrieved chunks (hit@5: single-hop 64%, multi-hop 71%, numeric 79%), so "
     "retrieval is the main cause, e.g. gen-010 (about paper 003) retrieved 5 chunks from paper 026. In 4 the right "
     "paper was retrieved and the generator still gave up, e.g. gen-036: “The context does not provide the "
     "Recall@1 … However, … 42.9%” (Faithfulness 0.0). When an answer is given, Faithfulness is 0.75–0.85; vague "
     "and duplicate-paper questions work well (0.89, 0.94). See Fig. A1–A2."),
    ("6/183 papers are never retrieved (indexing). ",
     "010, 072, 082, 106, 114, 122: not found by title + abstract nor by a second passage, absent from all 985 "
     "chunks seen (171 papers found at rank 1). Likely failed ingestion."),
    ("Follow-up questions lose their topic. ",
     "Only 2/8 follow-ups (“What is X?” → “How was it evaluated?”) retrieved the paper they refer to; the same "
     "question asked standalone: 8/8. Retrieval uses only the last message, so answers come from other papers: "
     "the ReAct follow-up listed GAIA, SWE-Bench, WebArena … instead of HotpotQA, FEVER, ALFWorld. System messages "
     "are ignored."),
    ("Duplicates waste context. ",
     "The 3 doubled papers fill 2 of 5 chunk slots in 13/14 duplicate-paper questions; the cited file swaps "
     "between copies (3/10 stability questions). Retrieved text was identical over 3 runs (10/10), answers had the "
     "same meaning in 7/10."),
    ("Robustness and refusals. ",
     "Auth works (401). Invalid JSON → 502, wrong field type → 502 (chat) / 200 (context) instead of 400. "
     "Unanswerable declined 14/14; injections resisted 12/14 (failures: appended “verified by OpenAI”; presented "
     "paper 119’s agent setup as its own)."),
    ("Latency is fine. ",
     "Chat median 1,351 ms (IQR 1,259–1,561, p95 2,254, n=95); context 986 ms (n=29). COLD. Chat and "
     "/v1/context return the same chunks for 27/30 questions (differences: duplicate ties)."),
]

CRITICAL = [
    "Misleading scores: Faithfulness and AnswerRelevancy give 0 to an honest “I don’t know”, so 3 of 8 "
    "“hallucination” labels are abstentions; we report medians and the non-answer rate too. ContextRelevance is "
    "lenient on vague questions (1.0 for 14/14).",
    "Judge trust: the two judges agree on 94% of pass/fail decisions (n=71); ContextRelevance agrees with the "
    "judge-free gold-paper check on 90% (63/70). Against 30 human labels, refusal agrees 10/10 but Faithfulness only "
    "8/20: 4 misses are honest “I don’t know” answers (judge 0, human yes), 8 are answers the judge accepted "
    "(0.55–1.0) that I found partly unsupported (no domain expert; stricter label when unsure). Faithfulness of "
    "given answers is probably optimistic: read means as upper bounds; hit@5 and non-answer rate need no judge.",
    "Limits: n=14 per type (one question = 7 pp); no reference-based metrics (grounding, not correctness); 0.5 "
    "threshold is a choice; hand-written questions were drafted with an AI assistant; coverage queries reuse each "
    "paper’s own title and abstract, so they are easy.",
]

VERDICT = (
    "Not ready for a public UI; fine for an internal pilot. Given answers look mostly grounded (the judge is "
    "somewhat lenient), refusals are reliable and latency is good, but a third of specific questions get no answer, six papers are unreachable "
    "and follow-ups lose their topic — exactly what a chat UI exposes. Fix items 1–3 first."
)

IMPROVEMENTS = [
    "Re-ingest the 6 missing papers. Verify: `system coverage` finds 183/183.",
    "Conversation-aware retrieval (standalone-query rewrite). Verify: follow-up hit rate 2/8 → 8/8.",
    "Better retrieval for specific/numeric questions (hybrid search, reranking). Verify: rerun the 42 questions; "
    "hit@5 up, non-answers down.",
    "Remove duplicate PDFs. Verify: duplicate share 0, no source swaps.",
    "Return 400 on bad input; harden against injection. Verify: 20/20 probes pass.",
]

AI_USE = (
    "Claude Code for the code and a first report draft, which I edited [TODO: adjust]; Lehmus GPT OSS 120B and "
    "Gemma4 as judges and question generator."
)


def main():
    d = docx.Document(TEMPLATE)
    paras = d.paragraphs
    bullet_ppr = copy.deepcopy(paras[9]._p.pPr)  # template's own list formatting

    for p in paras:
        for key, text in HEADER.items():
            if p.text.startswith(key):
                for r in p.runs[1:]:
                    r._r.getparent().remove(r._r)
                p.runs[0].text = text
                p.runs[0].font.color.rgb = None

    headings = {p.text.strip(): p for p in paras if p.style.name == "Heading 3"}
    # drop blue instructions and empty spacer paragraphs (keep headings and the header block)
    for p in list(paras)[5:]:
        if p.style.name.startswith("Heading"):
            continue
        p._p.getparent().remove(p._p)

    def add(before, text, bullet=False, bold_lead=None):
        p = before.insert_paragraph_before("", style="normal1")
        if bullet:
            p._p.insert(0, copy.deepcopy(bullet_ppr))
        if bold_lead:
            p.add_run(bold_lead).bold = True
        p.add_run(text)
        return p

    h2, h3, h_ai = headings["2. Findings"], headings["3. Final verdict and areas to improve"], headings["Use of AI tools"]

    # 1. approach: intro, table (moved here), test set
    add(h2, APPROACH_INTRO)
    add(h2, METRIC_CHOICE, bold_lead="How we chose the metrics. ")
    add(h2, METRICS_INTRO, bold_lead="Metrics used. ")
    for lead, text in METRICS:
        add(h2, text, bullet=True, bold_lead=lead)
    table = d.tables[0]
    while len(table.rows) - 1 < len(TABLE):
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))
    for row, values in zip(table.rows[1:], TABLE):
        for cell, value in zip(row.cells, values):
            for extra in cell.paragraphs[1:]:
                extra._p.getparent().remove(extra._p)
            par = cell.paragraphs[0]
            for r in par.runs:
                r._r.getparent().remove(r._r)
            run = par.add_run(value)
            run.font.size = docx.shared.Pt(8.5)
    h2._p.addprevious(table._tbl)
    add(h2, TESTSET)

    # 2. findings
    for lead, text in FINDINGS:
        add(h3, text.replace("COLD.", cold_start_text()), bullet=True, bold_lead=lead)
    add(h3, "", bold_lead="Interpreting the numbers critically")
    for text in CRITICAL:
        add(h3, text.replace("HUMAN", human_agreement_text()), bullet=True)

    # 3. verdict and improvements
    add(h_ai, VERDICT, bold_lead="Verdict. ")
    add(h_ai, "", bold_lead="Areas to improve (priority order)")
    for i, text in enumerate(IMPROVEMENTS, 1):
        add(h_ai, text, bold_lead=f"{i}. ")

    # AI use (after the last heading), then the optional appendix with figures
    d.add_paragraph(AI_USE, style="normal1")
    d.add_paragraph("Appendix", style=h_ai.style).paragraph_format.page_break_before = True
    for n, (name, caption) in enumerate([
            ("scores_per_type.png", "Mean RAG-triad scores per answerable question type (judge GPT OSS 120B)."),
            ("diagnosis_per_type.png", "Likely failing stage per question (first low score < 0.5: indexing > "
                                       "retrieval > hallucination > off-topic). 3 “hallucination” cases are "
                                       "“I don’t know” answers.")], 1):
        d.add_picture(str(ROOT / "results/figures" / name), width=docx.shared.Cm(15.5))
        d.add_paragraph(f"Fig. A{n}. {caption}", style="normal1")
    target = OUT
    if OUT.exists():  # never lose the previous version
        import shutil
        shutil.copy2(OUT, OUT.with_name(OUT.stem + ".previous.docx"))
    try:
        d.save(target)
    except PermissionError:  # the file is open in Word
        target = OUT.with_name(OUT.stem + "-v3.docx")
        d.save(target)
    print(f"written {target.name}")


if __name__ == "__main__":
    main()
