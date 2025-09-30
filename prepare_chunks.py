import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

PDF_PATH = "C:\\Users\\A S U S\\Downloads\\fake pdf.pdf"
reader = PyPDF2.PdfReader(PDF_PATH)


def extract_text(path):
  alltext = ""
  for page in reader.pages:
    alltext+=page.extract_text()+"\n"

    return alltext

def split_text(text, chunkSize = 100, overlap = 20):
  words = text.split()
  chunks = []
  start = 0
  while start<len(words):
    end = start+chunkSize
    chunk = words[start:end]
    chunks.append(chunk)
    start+=chunkSize-overlap

  return chunks

def save_build(chunks):
  model = SentenceTransformer("all-MiniLM-L6-v2")
  embeddings = model.encode(chunks, convert_to_numpy=True)
  if embeddings.dtype != np.float32:
    embeddings = embeddings.astype('float32')
  dimension = embeddings.shape[1]
  index = faiss.IndexFlatL2(dimension)
  index.add(embeddings)
  faiss.write_index(index, "faiss.index")
  with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f) 
  print(f"saved chunks_OUT = chunks.pkl, index_OUT = faiss.index  chunks size = {len(chunks)}")


if __name__ == "__main__":
  if not os.path.exists(PDF_PATH):
    raise SystemExit("PDF path not found. Change path and try again")
  alltext = extract_text(PDF_PATH)
  chunks = split_text(alltext)
  save_build(chunks)





