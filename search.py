import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def load_index(data_folder="data"):
    index = faiss.read_index(f"{data_folder}/index.faiss")
    with open(f"{data_folder}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def convert_distance_to_score(l2_distance):
    return round(100 / (1 + l2_distance), 1)


def search(query, k=5, data_folder="data"):
    index, chunks = load_index(data_folder)

    query_vector = MODEL.encode([query])
    query_vector = np.array(query_vector).astype(np.float32)

    distances, indices = index.search(query_vector, k)

    results = []
    for distance, index_position in zip(distances[0], indices[0]):
        if index_position == -1:
            continue

        chunk = chunks[index_position]
        results.append({
            "text":     chunk["text"],
            "source":   chunk["source"],
            "page":     chunk["page"],
            "score":    float(convert_distance_to_score(distance))
        })

    return results


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    if not query:
        print("Usage: python3 search.py your question here")
        sys.exit(1)

    print(f"\nSearching for: '{query}'\n")
    results = search(query)

    for i, result in enumerate(results, 1):
        print(f"--- Result {i} ---")
        print(f"Page:   {result['page']}")
        print(f"Score:  {result['score']}%")
        print(f"Source: {result['source']}")
        print(f"Text:   {result['text'][:300]}")
        print()
