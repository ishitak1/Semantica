# semantica

search your documents by the meaning of sentences instead of keywords?

## what it does

drop in any pdf. ask questions in plain english. 
it finds the most relevant paragraphs instantly. even if they don't contain your exact words.

no internet required, runs entirely on your machine.

## setup

```bash
git clone https://github.com/ishitak1/semantica
cd semantica
python3 -m venv venv
source venv/bin/activate        # windows: venv\Scripts\activate
pip install -r requirements.txt
```

## run

```bash
uvicorn app:app --reload
```

open http://localhost:8000 in your browser.
upload a pdf. start searching.

## how it works

- pdf text is extracted page by page using pymupdf
- text is split into overlapping chunks
- each chunk is converted into a vector using all-MiniLM-L6-v2
- vectors are stored in a faiss index on disk
- your query is embedded the same way and matched by vector distance

built without langchain, openai, or any paid api.