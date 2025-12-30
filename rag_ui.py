import pickle
import faiss
from sentence_transformers import SentenceTransformer
import gradio as gr
import os
from openai import OpenAI
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import time

nltk.download('punkt')

client = OpenAI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index.bin")
CHUNKS_PATH = os.path.join(BASE_DIR, "chunks.pkl")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# chunk'lar
index = faiss.read_index(INDEX_PATH)
with open(CHUNKS_PATH, "rb") as f:
    chunks = pickle.load(f)

model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# RAG + LLM
def answer_question(question):
    start_time = time.time()

    # Soru embedding
    q_emb = model.encode([question], convert_to_numpy=True)

    # En ilgili chunk
    D, I = index.search(q_emb, 1)
    reference = chunks[I[0][0]]

    # LLM prompt (kısa cevap)
    prompt = f"""
Aşağıdaki metne dayanarak soruyu EN FAZLA 3 TAMAMLANMIŞ CÜMLE ile cevapla.

METİN:
{reference}

SORU:
{question}

CEVAP:
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=200
    )

    generated = response.choices[0].message.content.strip()

    end_time = time.time()
    elapsed_time = end_time - start_time

    # BLEU hesapla
    smoothie = SmoothingFunction().method1
    bleu_score = sentence_bleu(
        [reference.split()],
        generated.split(),
        smoothing_function=smoothie
    )

    # ROUGE hesapla
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    rouge = scorer.score(reference, generated)

    rouge1 = rouge['rouge1'].fmeasure
    rougel = rouge['rougeL'].fmeasure

    return f"""CEVAP:
{generated}

METRİKLER:
BLEU: {bleu_score:.3f}
ROUGE-1: {rouge1:.3f}
ROUGE-L: {rougel:.3f}

Cevaplama Süresi: {elapsed_time:.2f} saniye
"""

# UI (GRADIO)
iface = gr.Interface(
    fn=answer_question,
    inputs="text",
    outputs="text",
    title="Yenidoğan Bebek Bakım RAG Sistemi",
    description="Sorunuzu sorunuz ve kısa ve net cevabınızı hemen alınız"
)

iface.launch()
