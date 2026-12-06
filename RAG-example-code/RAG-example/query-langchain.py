#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Load a saved FAISS index and run an interactive LangGraph Swarm RAG query loop.
Usage: python query-langchain.py [--index_dir faiss_index]
Run indexer.py first to build the index.
"""

import os, argparse, sys, uuid
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph_swarm import create_handoff_tool, create_swarm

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

    print("Loading index...")
    embeddings = HuggingFaceEmbeddings(model_name=model_emb)
    vs = FAISS.load_local(args.index_dir, embeddings, allow_dangerous_deserialization=True)
    retriever = vs.as_retriever(search_kwargs={"k": 8})
    print(f"Index loaded from: {args.index_dir}/")

    llm = ChatOpenAI(
        model=model_lm,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    @tool
    def rag_search(query: str) -> str:
        """Search the scientific paper index for relevant passages."""
        docs = retriever.invoke(query)[:8]
        return "\n\n".join(
            f"[{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')}] {d.page_content}"
            for d in docs
        )

    _BASE = (
        "You are a scientific literature assistant. "
        "You have access to rag_search — call it with targeted queries before answering. "
        "Use ONLY what rag_search returns. If the context does not contain the answer, say so explicitly. "
        "Cite every claim as (filename p.X)."
    )

    agent_general = create_agent(
        llm,
        tools=[rag_search],
        system_prompt=(
            f"{_BASE} Your job is synthesis: draw connections across papers, compare approaches, "
            "and give the user a coherent overview. Search with broad conceptual queries. "
            "Structure your answer as a short narrative that names each relevant paper."
        ),
        name="General Synthesizer",
    )

    agent_methods = create_agent(
        llm,
        tools=[rag_search],
        system_prompt=(
            f"{_BASE} Your job is to extract methodology. Search for terms like 'experimental setup', "
            "'training', 'dataset', 'architecture', 'evaluation protocol'. "
            "Structure your answer with headings: Data, Model, Training, Evaluation. "
            "Flag any details that are missing or underspecified."
        ),
        name="Methods Analyst",
    )

    agent_results = create_agent(
        llm,
        tools=[rag_search],
        system_prompt=(
            f"{_BASE} Your job is to extract results. Search for metric names, benchmark names, "
            "and comparison tables. Quote numbers exactly as reported. "
            "Structure your answer as a list: one bullet per finding, format as "
            "'[Paper]: metric = value (condition)'. Distinguish main results from ablations."
        ),
        name="Results Extractor",
    )

    agent_critique = create_agent(
        llm,
        tools=[rag_search],
        system_prompt=(
            f"{_BASE} Your job is critical review. Search for 'limitation', 'future work', "
            "'we did not', 'assumption', and narrow evaluation conditions. "
            "Adopt an adversarial posture: assume authors are overselling. "
            "Structure your answer as a list of concerns, each with supporting evidence from the text."
        ),
        name="Skeptical Reviewer",
    )

    router = create_agent(
        llm,
        tools=[
            create_handoff_tool(agent_name="Methods Analyst"),
            create_handoff_tool(agent_name="Results Extractor"),
            create_handoff_tool(agent_name="Skeptical Reviewer"),
            create_handoff_tool(agent_name="General Synthesizer"),
        ],
        system_prompt=(
            "Route to the best specialist:\n"
            "- methods/setup/dataset/architecture/evaluation -> Methods Analyst\n"
            "- results/numbers/metrics/ablations/comparisons -> Results Extractor\n"
            "- limitations/threats/critique/future work -> Skeptical Reviewer\n"
            "- otherwise -> General Synthesizer\n"
            "Always call one of the transfer tools."
        ),
        name="Router",
    )

    checkpointer = InMemorySaver()
    app = create_swarm(
        [router, agent_general, agent_methods, agent_results, agent_critique],
        default_active_agent="Router",
    ).compile(checkpointer=checkpointer)

    print("Ready. Ask questions (Ctrl+C to exit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            continue
        thread_id = str(uuid.uuid4())
        result = app.invoke(
            {"messages": [{"role": "user", "content": q}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        print(f"[{result['active_agent']}]\n{result['messages'][-1].content}")


if __name__ == "__main__":
    main()
