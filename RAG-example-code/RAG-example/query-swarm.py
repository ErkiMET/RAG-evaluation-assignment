#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Load a saved FAISS index and run the interactive Swarm RAG query loop.
Usage: python query.py [--index_dir faiss_index]
Run indexer.py first to build the index.
"""

import os, argparse, sys
from openai import OpenAI
from swarm import Swarm, Agent
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

model_emb = "sentence-transformers/all-mpnet-base-v2"
model_lm = "openai/gpt-4.1-mini"  # OpenRouter model ID

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dir", default="faiss_index")
    args = ap.parse_args()

    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY.startswith("your-"):
        sys.exit("OPENROUTER_API_KEY is not set. Add your key to the .env file.")

    print('Loading index...')
    embeddings = HuggingFaceEmbeddings(model_name=model_emb)
    vs = FAISS.load_local(args.index_dir, embeddings, allow_dangerous_deserialization=True)
    retriever = vs.as_retriever(search_kwargs={"k": 8})
    print(f"Index loaded from: {args.index_dir}/")

    oai = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    def rag_search(query, k: int = 8):
        docs = retriever.invoke(query)[:k]
        return "\n\n".join(
            f"[{d.metadata.get('source','?')} p.{d.metadata.get('page','?')}] {d.page_content}"
            for d in docs
        )

    client = Swarm(client=oai)

    _BASE = (
        "You are a scientific literature assistant. "
        "You have access to rag_search — call it with targeted queries before answering. "
        "Use ONLY what rag_search returns. If the context does not contain the answer, say so explicitly. "
        "Cite every claim as (filename p.X)."
    )

    agent_general = Agent(
        name="General Synthesizer",
        model=model_lm,
        instructions=(
            f"{_BASE} Your job is synthesis: draw connections across papers, compare approaches, "
            "and give the user a coherent overview. Search with broad conceptual queries. "
            "Structure your answer as a short narrative that names each relevant paper."
        ),
        functions=[rag_search],
    )
    agent_methods = Agent(
        name="Methods Analyst",
        model=model_lm,
        instructions=(
            f"{_BASE} Your job is to extract methodology. Search for terms like 'experimental setup', "
            "'training', 'dataset', 'architecture', 'evaluation protocol'. "
            "Structure your answer with headings: Data, Model, Training, Evaluation. "
            "Flag any details that are missing or underspecified."
        ),
        functions=[rag_search],
    )
    agent_results = Agent(
        name="Results Extractor",
        model=model_lm,
        instructions=(
            f"{_BASE} Your job is to extract results. Search for metric names, benchmark names, "
            "and comparison tables. Quote numbers exactly as reported. "
            "Structure your answer as a list: one bullet per finding, format as "
            "'[Paper]: metric = value (condition)'. Distinguish main results from ablations."
        ),
        functions=[rag_search],
    )
    agent_critique = Agent(
        name="Skeptical Reviewer",
        model=model_lm,
        instructions=(
            f"{_BASE} Your job is critical review. Search for 'limitation', 'future work', "
            "'we did not', 'assumption', and narrow evaluation conditions. "
            "Adopt an adversarial posture: assume authors are overselling. "
            "Structure your answer as a list of concerns, each with supporting evidence from the text."
        ),
        functions=[rag_search],
    )

    def route_to_methods():  return agent_methods
    def route_to_results():  return agent_results
    def route_to_critique(): return agent_critique
    def route_to_general():  return agent_general

    router = Agent(
        name="Router",
        model=model_lm,
        instructions="""Route to best specialist:
- methods/setup/dataset/metrics -> Methods Analyst
- results/numbers/ablations/comparisons -> Results Extractor
- limitations/threats/critique -> Skeptical Reviewer
- otherwise -> General Synthesizer
Return ONLY by calling one routing function.""",
        functions=[route_to_methods, route_to_results, route_to_critique, route_to_general],
    )

    print("Ready. Ask questions (Ctrl+C to exit).")
    while True:
        q = input("\n> ").strip()
        if not q: continue
        response = client.run(agent=router, messages=[{"role": "user", "content": q}])
        print(f"[{response.agent.name}]\n{response.messages[-1]['content']}")

if __name__ == "__main__":
    main()
