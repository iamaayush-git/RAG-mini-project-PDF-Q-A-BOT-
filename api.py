from pydantic import BaseModel
import google.generativeai as genai
import os
from dotenv import load_dotenv
import faiss
import pickle
from fastapi import FastAPI
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv()

print("api page running")
app = FastAPI()

model = SentenceTransformer("all-MiniLM-L6-v2")

# setup gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
gemini = genai.GenerativeModel("models/gemini-2.5-flash")


# getting index and chunks
index = faiss.read_index("faiss.index")
with open("chunks.pkl", "rb") as f:
  chunks = pickle.load(f)


class AskQuestion(BaseModel):
  question:str

@app.post("/ask")
def ask(req:AskQuestion):
  query_embeddings = model.encode([req.question], convert_to_numpy=True)
  if query_embeddings.dtype != np.float32:
    query_embeddings = query_embeddings.astype('float32')
  
  k=3
  D, I = index.search(query_embeddings, k)
  retrieved = [chunks[i] for i in I[0]]
  context = "\n\n".join(f"[{i+1}{c} ]" for i,c  in enumerate(retrieved))

  prompt = f"""
          You are a helpful assistant. Answer the user's question using only the CONTEXT below.\n
          If the answer is not in the context, say 'I could not find the answer in the provided document.\n\n
          CONTEXT: {context}\n
          QUESTION:{req.question}\n
          """
  response = gemini.generate_content(prompt)
  answer = response.text.strip()
  citation = [{f"index = {I[0][i]}, Distance = {D[0][i]}, Chunk = {retrieved[i][:200]}"} for i in range(len(retrieved))]
  return {"answer":answer, "citation":citation}
  

  



