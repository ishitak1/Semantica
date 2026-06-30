import os
import json
import pickle
import numpy as np
import faiss
from datetime import datetime
from pathlib import Path
from sentence_transformers import SentenceTransformer
from extractor import extract_pages
from chunker import chunk_text

MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def load_manifest(data_folder):
    manifest_path = f"{data_folder}/manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            return json.load(f)
    return {}


def save_manifest(manifest, data_folder):
    with open(f"{data_folder}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def load_existing_data(data_folder):
    index_path = f"{data_folder}/index.faiss"
    chunks_path = f"{data_folder}/chunks.pkl"

    if os.path.exists(index_path) and os.path.exists(chunks_path):
        print("Found existing index. Loading...")
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        print(f"Loaded {len(chunks)} existing chunks")
        return index, chunks

    return None, []


def build_index(pdf_folder="pdfs", data_folder="data", strategy="fixed"):
    os.makedirs(data_folder, exist_ok=True)

    manifest = load_manifest(data_folder)
    index, all_chunks = load_existing_data(data_folder)

    pdf_files = list(Path(pdf_folder).glob("*.pdf"))
    new_files = [f for f in pdf_files if f.name not in manifest]

    if not new_files:
        print("No new PDFs to index. Everything is up to date.")
        return

    print(f"Found {len(new_files)} new PDF(s) to index")

    new_chunks = []

    for pdf_file in new_files:
        print(f"\nProcessing: {pdf_file.name}")
        pages = extract_pages(str(pdf_file))
        print(f"  {len(pages)} pages extracted")

        file_chunks = []
        for page_num, text in pages:
            chunks = chunk_text(text, source=pdf_file.name,
                                page_num=page_num, strategy=strategy)
            file_chunks.extend(chunks)

        print(f"  {len(file_chunks)} chunks created using '{strategy}' strategy")
        new_chunks.extend(file_chunks)

        manifest[pdf_file.name] = {
            "indexed_at": datetime.now().isoformat(),
            "pages": len(pages),
            "chunks": len(file_chunks),
            "strategy": strategy
        }

    print(f"\nEmbedding {len(new_chunks)} new chunks...")
    texts = [c["text"] for c in new_chunks]
    embeddings = MODEL.encode(texts, batch_size=32, show_progress_bar=True)

    dim = embeddings.shape[1]

    if index is None:
        print("Creating new FAISS index...")
        index = faiss.IndexFlatL2(dim)

    index.add(embeddings.astype(np.float32))
    all_chunks.extend(new_chunks)

    faiss.write_index(index, f"{data_folder}/index.faiss")
    with open(f"{data_folder}/chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)
    save_manifest(manifest, data_folder)

    print(f"\nDone.")
    print(f"Total chunks in index: {len(all_chunks)}")
    print(f"Manifest updated: {list(manifest.keys())}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["fixed", "semantic"],
                        default="fixed", help="Chunking strategy")
    parser.add_argument("--pdf-folder", default="pdfs")
    parser.add_argument("--data-folder", default="data")
    args = parser.parse_args()

    build_index(
        pdf_folder=args.pdf_folder,
        data_folder=args.data_folder,
        strategy=args.strategy
    )
