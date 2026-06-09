from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import os
import fitz
import faiss
import pickle
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from chunker import chunk_text

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

app = FastAPI(title="LexiScan AI")

UPLOAD_FOLDER = "uploads"
VECTOR_FOLDER = "vectorstore"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_FOLDER, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "LexiScan AI Backend Running"}


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        return {"error": "Only PDF files are allowed"}

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    doc = fitz.open(file_path)

    all_chunks = []
    metadata = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()

        if text.strip():
            chunks = chunk_text(text)

            for chunk in chunks:
                all_chunks.append(chunk)
                metadata.append({
                    "page": page_num,
                    "text": chunk
                })

    if len(all_chunks) == 0:
        return {
            "message": "PDF uploaded, but no selectable text found. It may be a scanned PDF.",
            "filename": file.filename,
            "total_pages": len(doc)
        }

    embeddings = embedding_model.encode(all_chunks)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(VECTOR_FOLDER, "legal_index.faiss"))

    with open(os.path.join(VECTOR_FOLDER, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    return {
        "message": "PDF uploaded, chunked, embedded, and stored in FAISS successfully",
        "filename": file.filename,
        "total_pages": len(doc),
        "total_chunks": len(all_chunks)
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        index_path = os.path.join(VECTOR_FOLDER, "legal_index.faiss")
        metadata_path = os.path.join(VECTOR_FOLDER, "metadata.pkl")

        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            return {"error": "No document indexed yet. Please upload a PDF first."}

        index = faiss.read_index(index_path)

        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)

        query_embedding = embedding_model.encode([request.question])
        query_embedding = np.array(query_embedding).astype("float32")

        distances, indices = index.search(query_embedding, k=3)

        retrieved_chunks = []

        for idx in indices[0]:
            if idx != -1:
                retrieved_chunks.append(metadata[idx])

        context = "\n\n".join([chunk["text"] for chunk in retrieved_chunks])

        prompt = f"""
You are LexiScan AI, a legal document assistant.

Answer ONLY using the provided document context.
Do not use outside knowledge.

Context:
{context}

Question:
{request.question}

If the answer is not present in the context, reply exactly:
Not enough evidence found in the document.
"""

        response = gemini_model.generate_content(prompt)

        return {
            "question": request.question,
            "answer": response.text,
            "sources": retrieved_chunks
        }

    except Exception as e:
        return {"error": str(e)}