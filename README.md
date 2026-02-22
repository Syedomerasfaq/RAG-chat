# 🤖 PdfKit RAG Chatbot

A Conversational Retrieval-Augmented Generation (RAG) chatbot built
using:

-   🧠 LangChain
-   📄 FAISS Vector Database
-   🤗 HuggingFace Sentence Transformers
-   ⚡ Ollama (DeepSeek / Llama / etc.)
-   🎨 Streamlit

This application allows users to ask natural language questions about a
PDF document using semantic search combined with a local LLM.

------------------------------------------------------------------------

## 🚀 Features

-   📄 PDF-based knowledge retrieval
-   🔍 Semantic similarity search using FAISS
-   🧠 High-quality embeddings with `all-mpnet-base-v2`
-   💬 Conversational memory support
-   ⚡ Local LLM inference via Ollama
-   🖥 Clean Streamlit chat interface

------------------------------------------------------------------------

## 🏗 Project Structure

rag-project/ │ ├── webapp/ │ ├── pdf_rag_chatbot.py │ └── pdkkit_db/ │
├── index.faiss │ └── index.pkl │ ├── requirements.txt └── README.md

------------------------------------------------------------------------

## ⚙️ Installation

### 1️⃣ Create Virtual Environment

python -m venv venv

Activate:

Windows: venv`\Scripts`{=tex}`\activate`{=tex}

Mac/Linux: source venv/bin/activate

------------------------------------------------------------------------

### 2️⃣ Install Dependencies

pip install -r requirements.txt

------------------------------------------------------------------------

### 3️⃣ Install Ollama

Download from: https://ollama.com

Pull the model:

ollama pull deepseek-r1

Start Ollama:

ollama serve

------------------------------------------------------------------------

## ▶️ Run the Application

streamlit run webapp/pdf_rag_chatbot.py

Open browser: http://localhost:8501

------------------------------------------------------------------------

## 🧠 How It Works

1.  The PDF document is split into semantic chunks.
2.  Chunks are embedded using `all-mpnet-base-v2`.
3.  Embeddings are stored inside FAISS.
4.  User question retrieves relevant chunks.
5.  Context + chat history is sent to the LLM.
6.  The LLM generates a grounded response.

------------------------------------------------------------------------

## ⚠️ Important Notes

-   The FAISS database must be created using the SAME embedding model
    used during loading.
-   Recommended Python version: 3.10 or 3.11
-   Clear Streamlit cache if needed:

streamlit cache clear

------------------------------------------------------------------------

## 🛠 Tech Stack

-   Python
-   Streamlit
-   LangChain
-   FAISS
-   Sentence Transformers
-   Ollama

------------------------------------------------------------------------

## 👨‍💻 Author

Built as a local conversational RAG demo project.
