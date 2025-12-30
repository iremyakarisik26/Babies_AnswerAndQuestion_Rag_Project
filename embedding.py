import pdfplumber
import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer

# PDF'ten metin çıkarma

def extract_text_from_pdf(pdf_path):
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    return full_text


# Metni parçalara bölme (chunking)

def chunk_text(text, chunk_size=120,overlap=30):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start = end - overlap
    return chunks


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
OVERLAP = 50

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "data", "yenidogan_bakim.pdf")
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(BASE_DIR, "chunks.pkl")


if __name__ == "__main__":
    # PDF oku
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError("PDF bulunamadı!")
    print("PDF okuma...")
    text = extract_text_from_pdf(PDF_PATH)

    # Chunk
    chunks = chunk_text(text, CHUNK_SIZE, OVERLAP)
    print(f"Toplam chunk sayısı: {len(chunks)}")

    # Embedding
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    embeddings = model.encode(
        chunks,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    dimension = embeddings.shape[1]
    print(f"Embedding boyutu: {dimension}")

    # FAISS index
    print("FAISS index oluşturuluyor...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Kaydet
    print("Index ve chunk'lar kaydediliyor...")
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("Embedding + FAISS işlemi tamamlandı!")
