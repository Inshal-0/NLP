!pip install -q pypdf chromadb sentence-transformers transformers torch


import re
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM



# NOTE: Replace 'student_handbook.pdf' with the actual path to your PDF file
pdf_path = "student_handbook.pdf"  

documents = []
with open(pdf_path, "rb") as f:
    reader = PdfReader(f)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text.strip():
            documents.append({
                'page': page_num,
                'text': text
            })

print(f"Loaded {len(documents)} pages.")



def chunk_text(text, chunk_size=800, overlap=150):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += chunk_size - overlap
    return chunks

chunks = []
metadata = []

for doc in documents:
    page_chunks = chunk_text(doc['text'])
    for chunk_id, chunk in enumerate(page_chunks):
        chunks.append(chunk)
        metadata.append({
            'page': doc['page'],
            'chunk_id': chunk_id,
            'source': 'Student Handbook 2025'  # You can change this label
        })

print(f"Total chunks: {len(chunks)}")



embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embedding_model.encode(chunks, show_progress_bar=True)
print(f"Embedding shape: {embeddings.shape}")  # Should be (num_chunks, 384)



client = chromadb.Client()

# Delete existing collection if it exists (for clean reruns)
try:
    client.delete_collection('student_handbook')
except:
    pass

collection = client.create_collection('student_handbook')

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    metadatas=metadata,
    embeddings=embeddings.tolist()
)

print("Collection created successfully!")



def retrieve(query, top_k=3):
    """Retrieve the top_k most relevant chunks for a query."""
    query_embedding = embedding_model.encode([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )
    return results



model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def generate_answer(prompt):
    """Generate an answer using the LLM."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=150)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def answer_question(query):
    """Full RAG pipeline: Retrieve -> Prompt -> Generate."""
    results = retrieve(query, top_k=3)
    context = "\n\n".join(results['documents'][0])
    
    prompt = f"""
Use only the provided context to answer the question. Do not use outside knowledge.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}

Answer:
"""
    answer = generate_answer(prompt)
    return answer, results



questions = [
    'What is the minimum attendance requirement?',
    'What happens if a student remains absent for 30 days?',
    'What is the policy for freezing a semester?'
]

print("\n" + "="*50)
print("STARTING RAG TESTS")
print("="*50 + "\n")

for q in questions:
    answer, results = answer_question(q)
    print(f"Question: {q}")
    print(f"Answer: {answer}")
    print("\nSources:")
    for meta in results['metadatas'][0]:
        print(f"  - Page {meta['page']} | Chunk {meta['chunk_id']}")
    print("\n" + "-"*50 + "\n")