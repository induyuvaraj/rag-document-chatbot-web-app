"""Core RAG steps: read, chunk, embed, store, retrieve, answer."""
import time
import uuid

import chromadb
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

CHAT_MODEL = "gemini-3.8-flash"
BACKUP_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"


def read_pages(file):
    """Return (page_number, text) pairs from a PDF or text file."""
    if file.name.lower().endswith(".pdf"):
        return [(n, p.extract_text() or "") for n, p in enumerate(PdfReader(file).pages, 1)]
    return [(1, file.read().decode("utf-8", errors="ignore"))]


def chunk_text(text, size=1000, overlap=150):
    """Split text into overlapping pieces so context is not lost at the edges."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def embed(client, texts, task):
    vectors = []
    for i in range(0, len(texts), 100):  # send in batches
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 100],
            config=types.EmbedContentConfig(task_type=task),
        )
        vectors += [e.values for e in result.embeddings]
    return vectors


def build_index(client, files):
    docs, metas = [], []
    for file in files:
        for page, text in read_pages(file):
            for chunk in chunk_text(text):
                docs.append(chunk)
                metas.append({"source": file.name, "page": page})
    if not docs:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")

    db = chromadb.EphemeralClient()
    # unique name, so two browser sessions never overwrite each other
    collection = db.create_collection(f"docs-{uuid.uuid4().hex}",
                                      metadata={"hnsw:space": "cosine"})
    vectors = embed(client, docs, "RETRIEVAL_DOCUMENT")
    collection.add(ids=[str(i) for i in range(len(docs))],
                   documents=docs, metadatas=metas, embeddings=vectors)
    return collection


def generate(client, prompt):
    """Retry when the model is busy, then switch to the backup model."""
    last_error = None
    for model in (CHAT_MODEL, BACKUP_MODEL):
        for wait in (2, 5, 0):
            try:
                return client.models.generate_content(model=model, contents=prompt).text
            except errors.ServerError as e:
                last_error = e
                time.sleep(wait)
    raise last_error


def answer(client, collection, question, k=4):
    query = embed(client, [question], "RETRIEVAL_QUERY")
    hits = collection.query(query_embeddings=query, n_results=min(k, collection.count()))
    sources = list(zip(hits["documents"][0], hits["metadatas"][0]))
    context = "\n\n".join(f"[{m['source']}, page {m['page']}]\n{d}" for d, m in sources)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you could not find it in the documents. "
        "Mention the file name and page you used.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return generate(client, prompt), sources


def make_client(api_key):
    return genai.Client(api_key=api_key)
