# Multi-PDF Question Answering System

A RAG-based application that allows users to upload multiple PDF documents and ask questions based on their content.

## Features

- Upload multiple PDFs
- Extract text from PDFs
- Chunk text into smaller pieces
- Generate embeddings
- Store embeddings in ChromaDB
- Retrieve relevant content
- Generate answers using Gemini

## Technologies Used

- Python
- Streamlit
- LangChain
- Gemini API
- ChromaDB

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py