## Process Flow
# Start --> Load Document --> Split Text --> Embedding --> Storage --> End

## Environment 
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY") # Get the OpenAI API key

## Required Module
from typing import TypedDict, List, Any
from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from pathlib import Path

data_directory = "./input_data"
vector_directory = "./vector_data"
chunk_size = 1000
chunk_overlap = 100

## Required Functions

class DocState(TypedDict):
    documents: List[Any]
    chunks: List[Any]
    status: str

def load_docs(state):
    from pathlib import Path
    all_docs = []
    for file in Path(data_directory).glob("*"):
        ext = file.suffix.lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(file))
            elif ext == ".txt":
                loader = TextLoader(str(file))
            elif ext == ".docx":
                loader = Docx2txtLoader(str(file))
            else:
                print(f"Skipping unsupported file: {file.name}")
                continue
            
            docs = loader.load()
            # Keep only text content (ignore images or empty)
            docs = [d for d in docs if d.page_content.strip()]
            if docs:
                all_docs.extend(docs)
                print(f"Loaded {len(docs)} pages from {file.name}")
            else:
                print(f"No text extracted from {file.name}")

        except Exception as e:
            print(f"Error loading {file.name}: {e}")
            pass  

    return {"documents": all_docs, "chunks": [], "status": "loaded"}

def split_docs(state):
    docs = state["documents"]

    if not docs:
        raise ValueError("No documents found. Check input folder or file formats.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    return {"documents": docs, "chunks": chunks, "status": "split"}

def embed_store(state):
    chunks = state["chunks"]

    if not chunks:
        raise ValueError("No text chunks found. Pipeline cannot continue.")

    embeddings = OpenAIEmbeddings()
    db = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=vector_directory)
    db.persist()

    return {"documents": state["documents"], "chunks": chunks, "status": "stored"}

## Buid Graph
graph = StateGraph(DocState)

graph.add_node("load_docs", load_docs)
graph.add_node("split_docs", split_docs)
graph.add_node("embed_store", embed_store)

graph.add_edge(START, "load_docs")
graph.add_edge("load_docs", "split_docs")
graph.add_edge("split_docs", "embed_store")
graph.add_edge("embed_store", END)

pipeline = graph.compile()

if __name__ == "__main__":
    result = pipeline.invoke({"documents": [], "chunks": [], "status": ""})
    print("Pipeline finished:", result)