import re

def chunk_fixed(text, source, page_num, chunk_size=350, overlap=75):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append({
                "text": chunk_text,
                "source": source,
                "page": page_num,
                "strategy": "fixed"
            })

        if end >= len(words):
            break

        start += (chunk_size - overlap)

    return chunks


def chunk_semantic(text, source, page_num, max_words=200):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        word_count = len(sentence.split())

        if current_word_count + word_count > max_words and current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append({
                "text": chunk_text,
                "source": source,
                "page": page_num,
                "strategy": "semantic"
            })
            current_sentences = [current_sentences[-1], sentence]
            current_word_count = len(current_sentences[-2].split()) + word_count
        else:
            current_sentences.append(sentence)
            current_word_count += word_count

    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append({
            "text": chunk_text,
            "source": source,
            "page": page_num,
            "strategy": "semantic"
        })

    return chunks


def chunk_text(text, source, page_num, strategy="fixed"):
    if strategy == "semantic":
        return chunk_semantic(text, source, page_num)
    else:
        return chunk_fixed(text, source, page_num)
