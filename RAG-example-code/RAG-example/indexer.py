#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Build and save a FAISS vector index from a directory of PDFs.
Usage: python indexer.py [--pdf_dir pdf] [--index_dir faiss_index]
"""

import os, argparse, sys
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

model_emb = "sentence-transformers/all-mpnet-base-v2"
model_lm = "openai/gpt-4.1-mini"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_dir", default="pdf")
    ap.add_argument("--index_dir", default="faiss_index")
    ap.add_argument("--chunk_size", default=600)
    ap.add_argument("--chunk_overlap", default=100)
    args = ap.parse_args()

    docs = []
    pdf_files = sorted(fn for fn in os.listdir(args.pdf_dir) if fn.lower().endswith(".pdf"))
    for fn in pdf_files:
        loaded = PyPDFLoader(os.path.join(args.pdf_dir, fn)).load()
        docs += loaded
        print(f"  Loaded {fn}: {len(loaded)} pages")
    print(f"Total pages loaded: {len(docs)}")

    splits = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap).split_documents(docs)
    print(f"Total chunks after splitting: {len(splits)}")

    embeddings = HuggingFaceEmbeddings(model_name=model_emb)
    vs = FAISS.from_documents(splits, embeddings)
    vs.save_local(args.index_dir)
    print(f"Index saved to: {args.index_dir}/")

if __name__ == "__main__":
    main()
