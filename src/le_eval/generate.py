"""Test-set generation with the Ragas TestsetGenerator on sampled papers (design D6, task 5.3)."""
from __future__ import annotations

import random
import re

NUMERIC_QUESTION = re.compile(
    r"\b(how many|how much|what percentage|what percent|what proportion|what (?:accuracy|score|rate|number|"
    r"success rate|improvement|value)|by how much|how large|how long|what fraction)\b|%", re.IGNORECASE)


def select_chunks(text: str, per_paper: int = 4, seed: int = 42, size: int = 2000) -> list[str]:
    """Split text into ~size-character chunks; keep the first (abstract), the most number-dense one
    (results, for numeric questions) and random others, chosen reproducibly with the seed."""
    words, chunks, current = text.split(), [], []
    for word in words:
        current.append(word)
        if sum(len(w) + 1 for w in current) >= size:
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    if len(chunks) <= per_paper:
        return chunks
    numeric = max(range(1, len(chunks)), key=lambda i: len(re.findall(r"\d+(?:\.\d+)?\s?%|\d+\.\d+", chunks[i])))
    picked = [0, numeric]
    others = [i for i in range(1, len(chunks)) if i != numeric]
    picked += random.Random(seed).sample(others, per_paper - 2)
    return [chunks[i] for i in sorted(set(picked))]


_NUMBER = re.compile(r"\d+(?:\.\d+)?\s?%|\d+\.\d+")


def numeric_chunk(chunks: list[str]) -> str:
    """The most number-dense chunk (results tables/text): the source for numeric questions."""
    return max(chunks, key=lambda c: len(_NUMBER.findall(c)))


def restrict_styles(scenarios: list) -> list:
    """Replace Ragas' misspelled/poor-grammar query styles: fuzzy wording is covered by the hand-written
    `vague` type, and noisy generated questions would blur the per-type results."""
    from ragas.testset.synthesizers.base import QueryStyle

    keep = (QueryStyle.PERFECT_GRAMMAR, QueryStyle.WEB_SEARCH_LIKE)
    for i, scenario in enumerate(scenarios):
        if scenario.style not in keep:
            scenario.style = keep[i % 2]
    return scenarios


NUMERIC_INSTRUCTION = (" The query MUST ask for a specific number, percentage or other quantitative result that is "
                       "stated in the context (for example an accuracy, improvement or count), and the answer MUST "
                       "contain that number.")


def numeric_synthesizer(llm):
    """A single-hop synthesizer whose query prompt asks for quantitative results."""
    from ragas.testset.synthesizers import SingleHopSpecificQuerySynthesizer
    from ragas.testset.synthesizers.single_hop.prompts import QueryAnswerGenerationPrompt

    prompt = QueryAnswerGenerationPrompt()  # own instance: the default prompt object is shared between synthesizers
    prompt.instruction = prompt.instruction + NUMERIC_INSTRUCTION
    return SingleHopSpecificQuerySynthesizer(llm=llm, name="single_hop_numeric",
                                             generate_query_reference_prompt=prompt)


def classify_generated(synthesizer: str, question: str, reference: str) -> str:
    if synthesizer.startswith("multi_hop"):
        return "multi_hop"
    has_number = bool(re.search(r"\d", reference or ""))
    if synthesizer == "single_hop_numeric" and has_number:  # prompted to ask for a reported number
        return "numeric"
    if NUMERIC_QUESTION.search(question) and has_number:
        return "numeric"
    return "single_hop"


def _overlap(a: str, b: str) -> float:
    ta, tb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def _source_of(context: str, chunks_by_doc: dict[str, list[str]]) -> str | None:
    best, best_score = None, 0.0
    for doc, chunks in chunks_by_doc.items():
        for chunk in chunks:
            if context in chunk or chunk in context:
                return doc
            score = _overlap(context, chunk)
            if score > best_score:
                best, best_score = doc, score
    return best if best_score >= 0.6 else None


def _personas():
    from ragas.testset.persona import Persona

    # Target users from the brief: developers learning AI Engineering. Fixed personas also avoid LLM-generated
    # persona names with stray whitespace, which break Ragas' persona lookup.
    return [
        Persona(name="AI engineering student",
                role_description="A university student learning AI engineering who asks about concepts, methods "
                                 "and results described in research papers."),
        Persona(name="Software developer",
                role_description="A developer building LLM agents and RAG systems who wants practical details: "
                                 "architectures, design choices and reported performance numbers."),
        Persona(name="ML researcher",
                role_description="A researcher comparing approaches across papers, interested in evaluation "
                                 "setups, benchmarks, limitations and how methods relate to each other."),
    ]


class _LazyPersonas(list):
    def __iter__(self):
        if not len(self):
            self.extend(_personas())
        return super().__iter__()


PERSONAS = _LazyPersonas()


GROUNDING_PROMPT = (
    "You check reference answers for a test set.\n"
    "Passages:\n{contexts}\n\nReference answer:\n{reference}\n\n"
    "Answer 'pass' if every factual statement in the reference answer is supported by the passages, "
    "otherwise 'fail'."
)


def grounding_judge(llm):
    """Async callable (reference, contexts) -> bool, using a pass/fail Ragas DiscreteMetric."""
    from ragas.metrics import DiscreteMetric

    metric = DiscreteMetric(name="reference_grounded", allowed_values=["pass", "fail"], prompt=GROUNDING_PROMPT)

    async def judge(reference: str, contexts: list[str]) -> bool:
        if not reference or not contexts:
            return False
        result = await metric.ascore(llm=llm, reference=reference, contexts="\n---\n".join(contexts))
        return result.value == "pass"

    return judge


def build_testset(seed: int = 42, n_papers: int = 35, per_paper: int = 4, testset_size: int = 90,
                        per_type: int = 14, out_dir: str = "data") -> dict:
    """LIVE (Lehmus judge, no endpoint requests): generate, gate, balance, merge with hand-written, save."""
    import json
    import pathlib

    import asyncio

    import yaml
    from langchain_core.documents import Document
    from ragas.run_config import RunConfig
    from ragas.testset.graph import KnowledgeGraph, Node, NodeType
    from ragas.testset.transforms import apply_transforms, default_transforms_for_prechunked

    from le_eval.config import judge_settings
    from le_eval.judge import build_judge
    from le_eval.papers import PAPER_DIR, extract_text, list_papers, load_clusters, sample_papers
    from le_eval.testset import load_handwritten, load_jsonl, quality_gate, save_testset

    out = pathlib.Path(out_dir)
    settings = judge_settings()
    small = build_judge(settings, "small", keepalive=False)  # generator runs each stage in a new event loop

    sampled = sample_papers(list_papers(), load_clusters(), n=n_papers, seed=seed)
    chunks_by_doc = {p.filename: select_chunks(extract_text(PAPER_DIR / p.filename), per_paper, seed, size=1500)
                     for p in sampled}
    docs = [Document(page_content=c, metadata={"source": doc}) for doc, cs in chunks_by_doc.items() for c in cs]

    raw_path = out / "generated_raw.jsonl"
    if raw_path.exists():  # cache: never regenerate a finished generation run
        rows = load_jsonl(raw_path)  # not str.splitlines(): U+2028 can occur in paper text
    else:
        # 1) Knowledge graph with Ragas' own pre-chunked transforms (summaries, entities, themes, relationships).
        kg_path = out / "knowledge_graph.json"
        if kg_path.exists():
            kg = KnowledgeGraph.load(str(kg_path))
        else:
            kg = KnowledgeGraph(nodes=[Node(type=NodeType.CHUNK,
                                            properties={"page_content": d.page_content,
                                                        "document_metadata": d.metadata}) for d in docs])
            apply_transforms(kg, default_transforms_for_prechunked(small.llm, small.embeddings),
                             RunConfig(max_workers=4, timeout=300, seed=seed))
            kg.save(str(kg_path))
        # 2) Scenarios and samples per synthesizer, driven in one event loop: TestsetGenerator.generate() returned
        #    an empty testset with the Lehmus models although each stage works on its own (design D6).
        numeric_texts = {numeric_chunk(cs) for cs in chunks_by_doc.values()}
        numeric_kg = KnowledgeGraph(nodes=[n for n in kg.nodes if n.properties["page_content"] in numeric_texts])
        n_single, n_numeric = round(testset_size * 0.3), round(testset_size * 0.3)
        n_multi = (testset_size - n_single - n_numeric) // 2
        rows = asyncio.run(_synthesize_all(settings, kg, numeric_kg, n_single, n_numeric, n_multi, seed))
        with raw_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    generated = to_records(rows, chunks_by_doc)

    async def gate():
        large = build_judge(settings, "large")  # async client created inside this event loop
        return await quality_gate(generated, cached_judge(grounding_judge(large.llm_uncached), "cache/gate/verdicts.json"))

    accepted, dropped = asyncio.run(gate())
    review_path = out / "review_drops.yaml"
    review = yaml.safe_load(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    final, review_dropped = balance(accepted, review or {}, per_type, seed)
    dropped += review_dropped
    with (out / "testset_dropped.jsonl").open("w", encoding="utf-8") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    final += load_handwritten(out / "handwritten.yaml")
    save_testset(final, out)
    return {"generated": len(generated), "accepted": len(accepted), "dropped": len(dropped),
            "final": len(final), "sampled_papers": [p.number for p in sampled]}


def cached_judge(judge, path):
    """Persist grounding verdicts (JSON file keyed by a hash of reference + contexts) so rebuilding the test set
    after a review change does not re-ask the judge. Only successful verdicts are stored."""
    import hashlib
    import json
    import pathlib

    path = pathlib.Path(path)
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    async def wrapped(reference: str, contexts: list[str]) -> bool:
        key = hashlib.sha256(json.dumps([reference, contexts], ensure_ascii=False).encode()).hexdigest()
        if key not in store:
            store[key] = await judge(reference, contexts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(store), encoding="utf-8")
        return store[key]

    return wrapped


def balance(accepted: list[dict], review: dict[str, str], per_type: int = 14,
            seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Seeded pick of per_type questions per generated type, skipping ids excluded in the manual review
    (data/review_drops.yaml: id -> reason); excluded questions are returned as logged drops."""
    rng = random.Random(seed)
    final = []
    dropped = [{**r, "drop_reason": f"review: {review[r['id']]}"} for r in accepted if r["id"] in review]
    for type_ in ("single_hop", "multi_hop", "numeric"):
        pool = [r for r in accepted if r["type"] == type_]
        rng.shuffle(pool)  # shuffle before filtering: excluding one id does not reshuffle the others
        pool = [r for r in pool if r["id"] not in review]
        final += sorted(pool[:per_type], key=lambda r: r["id"])
    return final, dropped


async def _synthesize_all(settings, kg, numeric_kg, n_single, n_numeric, n_multi, seed, max_concurrency=4):
    import asyncio
    import logging
    import random as _random

    from ragas.testset.synthesizers import (MultiHopAbstractQuerySynthesizer, MultiHopSpecificQuerySynthesizer,
                                            SingleHopSpecificQuerySynthesizer)

    from le_eval.judge import build_judge

    import numpy as np

    np.random.seed(seed)  # Ragas samples scenario combinations with random/numpy
    _random.seed(seed)
    llm = build_judge(settings, "small").llm  # async client created inside this event loop
    plan = [(SingleHopSpecificQuerySynthesizer(llm=llm), kg, n_single),
            (numeric_synthesizer(llm), numeric_kg, n_numeric),
            (MultiHopSpecificQuerySynthesizer(llm=llm), kg, n_multi),
            (MultiHopAbstractQuerySynthesizer(llm=llm), kg, n_multi)]
    sem = asyncio.Semaphore(max_concurrency)
    log = logging.getLogger("le_eval.generate")

    async def one(synth, scenario):
        async with sem:
            try:
                s = await synth.generate_sample(scenario)
            except Exception as exc:  # logged and skipped; the quality gate/balance step absorbs the loss
                log.warning("sample failed (%s): %r", synth.name, exc)
                return None
        return {"user_input": s.user_input, "reference": s.reference,
                "reference_contexts": list(s.reference_contexts or []), "synthesizer_name": synth.name}

    rows = []
    for synth, graph, n in plan:
        scenarios = restrict_styles(await synth.generate_scenarios(n=n, knowledge_graph=graph,
                                                                   persona_list=list(PERSONAS)))
        results = await asyncio.gather(*(one(synth, sc) for sc in scenarios[:n]))
        rows += [r for r in results if r and r["user_input"]]
        print(f"{synth.name}: {len([r for r in results if r])}/{n}", flush=True)
    return rows


def to_records(rows: list[dict], chunks_by_doc: dict[str, list[str]], start: int = 1) -> list[dict]:
    records = []
    for n, row in enumerate(rows, start=start):
        contexts = list(row.get("reference_contexts") or [])
        sources = []
        for context in contexts:
            doc = _source_of(context, chunks_by_doc)
            if doc and doc not in sources:
                sources.append(doc)
        records.append({
            "id": f"gen-{n:03d}",
            "question": row["user_input"].strip(),
            "type": classify_generated(row.get("synthesizer_name", ""), row["user_input"], row.get("reference")),
            "origin": "generated",
            "expected_behaviour": "answer",
            "source_docs": sources,
            "reference": row.get("reference"),
            "reference_contexts": contexts,
        })
    return records
