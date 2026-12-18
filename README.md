# LlamaIndex Vector Storage & Chunking

A hands-on exploration of **LlamaIndex**, **Hugging Face embeddings**, and **ChromaDB** to understand how documents are processed, converted into vector embeddings, stored, and retrieved using semantic similarity.

## Overview

This project demonstrates the core building blocks of a Retrieval-Augmented Generation (RAG) pipeline.

Starting with a sample company policy document, the application loads the content, splits it into smaller chunks, generates vector embeddings, and stores them in a persistent ChromaDB collection. It then performs similarity-based retrieval to identify relevant chunks in response to a query.

## Pipeline

```text
Input Documents
      |
      v
Document Loading
      |
      v
Text Chunking
(SentenceSplitter)
      |
      v
Node Generation
      |
      v
Embedding Generation
(Hugging Face)
      |
      v
Vector Storage
(ChromaDB)
      |
      v
Similarity-based Retrieval
```

## Tech Stack

- **Python** – Core implementation
- **LlamaIndex** – Document processing, chunking, indexing and retrieval
- **Hugging Face** – Pretrained embedding model
- **all-MiniLM-L6-v2** – Generates 384-dimensional text embeddings
- **ChromaDB** – Persistent vector storage and similarity search

## Features

- Load documents from a local directory.
- Split document content using LlamaIndex's `SentenceSplitter`.
- Configure chunk size and overlap to experiment with different chunking strategies.
- Represent chunks as LlamaIndex Nodes.
- Generate embeddings using the Hugging Face `all-MiniLM-L6-v2` model.
- Store embeddings, text and metadata in ChromaDB.
- Persist vector data locally across program executions.
- Retrieve relevant chunks using semantic similarity search.

## Project Structure

```text
llamaindex-vector-db/
│
├── data/
│   └── company_policy.txt
│
├── storage/
│   └── chroma_db/       # Generated locally
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

The ChromaDB storage directory and Python virtual environment are excluded from version control. They are generated locally when the project is executed.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SarathiStacks/llamaindex-vector-db.git
cd llamaindex-vector-db
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python main.py
```

On the first execution, the Hugging Face embedding model may be downloaded and cached locally. The application will process the sample document, generate embeddings, store them in ChromaDB, and perform retrieval.

## Experiments

The project also explores how chunk size and overlap affect document splitting and retrieval quality.

| Experiment | Chunk Size | Chunk Overlap |
|---|---:|---:|
| A | 100 | 20 |
| B | 200 | 40 |
| C | 400 | 80 |

The experiments can be compared based on:

- Number of Nodes generated.
- Content and size of individual chunks.
- Relevance of retrieved results.
- Similarity scores returned during retrieval.

## Learning Outcomes

Through this implementation, the project explores:

- Document ingestion and preprocessing.
- Token-aware text chunking.
- LlamaIndex Documents and Nodes.
- Text embeddings and vector representations.
- Vector database collections and persistent storage.
- Similarity-based retrieval.
- The relationship between chunking strategy and retrieval quality.

## Scope

This is a learning-oriented implementation focused on understanding the document ingestion, embedding, vector storage, and retrieval stages of a RAG pipeline. It does not currently implement LLM-based response generation.

---

**Built as a hands-on exploration of LlamaIndex and vector databases.**