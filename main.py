import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os
import json
import urllib.request
with open(".env") as env_file:
    for line in env_file:
        key, value = line.strip().split("=", 1)
        os.environ[key] = value


df = pd.read_csv("full_dataset.csv")
df = df.head(5000).reset_index(drop=True)

print(df.head())
print(df.columns)
model = SentenceTransformer("all-MiniLM-L6-v2")
api_key = os.getenv("GEMINI_API_KEY")
documents = (
    "Question: " + df["input"].astype(str) +
    "\nAnswer: " + df["target"].astype(str)
).tolist()

embeddings = model.encode(documents)
embeddings = embeddings.astype("float32")

faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(embeddings.shape[1])

index.add(embeddings)

print("FAISS Ready!")
print("Done!")
def call_gemini(prompt):
    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-2.0-flash:generateContent"
        f"?key={api_key}"
    )

    data = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["candidates"][0]["content"]["parts"][0]["text"]
import gradio as gr
def search(question):
    query_embedding = model.encode([question])
    query_embedding = query_embedding.astype("float32")
    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, 3)

    retrieved_docs = [documents[i] for i in indices[0]]
    context = "\n\n".join(retrieved_docs)

    prompt = f"""
Answer using only the context below.
If the answer is not found, say:
I don't know based on the provided data.

Context:
{context}

Question:
{question}
"""

    return call_gemini(prompt)
demo = gr.Interface(
    fn=search,
    inputs="text",
    outputs="text",
    title="Simple RAG Search"
)

demo.launch()