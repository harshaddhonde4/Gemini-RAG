<div align="center">

# 🤔 Gemini Agentic RAG

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Google%20Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white"/>
  <img src="https://img.shields.io/badge/Qdrant-DC244C?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2Zy8+&logoColor=white"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white"/>
</p>

**A production-ready Agentic RAG (Retrieval-Augmented Generation) app powered by Google Gemini, Agno, Qdrant, and Exa AI — built with Streamlit.**

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [Configuration](#-configuration) • [Usage](#-usage)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **Agentic RAG** | Multi-agent pipeline: Query Rewriter → Retriever → RAG Agent |
| 📄 **PDF Ingestion** | Upload and chat with PDF documents |
| 🌐 **URL Ingestion** | Load and index any public webpage |
| 🔍 **Web Search Fallback** | Automatically falls back to Exa AI web search when no relevant docs found |
| 💬 **Conversational Memory** | Full chat history maintained across turns |
| 🧠 **Query Rewriting** | Automatically reformulates vague queries for better retrieval |
| ⚡ **Rate Limit Handling** | Auto-retry with live countdown on API rate limits |
| 🔒 **Secure API Keys** | All keys loaded from `.env` — never hardcoded |
| 🎛️ **Model Selector** | Switch Gemini models (2.5-flash, 2.0-flash, 1.5-flash) from the sidebar |

---

## 🏗️ Architecture

```
User Question
     │
     ▼
┌─────────────────────┐
│   Query Rewriter    │  ← gemini-2.0-flash
│ (Agno Agent)        │     Reformulates the question
└────────┬────────────┘
         │  Rewritten Query
         ▼
┌─────────────────────┐        ┌──────────────────┐
│  Qdrant Vector DB   │───────▶│  GeminiEmbedder  │
│  (Cloud / Memory)   │        │  embedding-001   │
└────────┬────────────┘        └──────────────────┘
         │  Relevant Chunks (or fallback ↓)
         ▼
┌─────────────────────┐
│  Web Search Agent   │  ← Exa AI  (fallback only)
│  (Agno Agent)       │
└────────┬────────────┘
         │  Context
         ▼
┌─────────────────────┐
│    RAG Agent        │  ← gemini-2.5-flash (selectable)
│  (Agno Agent)       │     Generates final answer
└────────┬────────────┘
         │
         ▼
     Response
```

---

## ⚡ Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/harshaddhonde4/Gemini-RAG.git
cd Gemini-RAG
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your API keys:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
QDRANT_URL=https://your-cluster.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key
EXA_API_KEY=your_exa_api_key          # optional — only for web search
```

### 4. Run the app

```bash
streamlit run appX.py
```

---

## 🔑 Configuration

### API Keys

| Key | Where to get it | Required? |
|---|---|---|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/app/apikey) | ✅ Yes |
| `QDRANT_URL` | [Qdrant Cloud](https://cloud.qdrant.io/) | ⚠️ Optional (falls back to in-memory) |
| `QDRANT_API_KEY` | [Qdrant Cloud](https://cloud.qdrant.io/) | ⚠️ Optional |
| `EXA_API_KEY` | [Exa AI](https://exa.ai/) | ⚠️ Optional (only for web search) |

> [!NOTE]
> If Qdrant Cloud is unavailable, the app automatically falls back to **in-memory vector storage**. The app still works fully — documents just won't persist between restarts.

### Sidebar Options

Once the app is running, configure everything from the sidebar:

- **🔑 API Configuration** — Enter / update API keys at runtime
- **🤖 Model Configuration** — Switch between `gemini-2.5-flash`, `gemini-2.0-flash`, `gemini-1.5-flash`
- **🌐 Web Search** — Enable/disable Exa AI fallback & domain filtering
- **🎯 Similarity Threshold** — Control how strict document retrieval is
- **📁 Data Upload** — Upload PDFs or enter URLs to index

---

## 📖 Usage

1. **Start the app** and enter your Google API Key in the sidebar (auto-filled from `.env`)
2. **Upload a PDF** or paste a **URL** in the sidebar — it will be chunked and indexed
3. **Ask questions** in the chat input — the pipeline will:
   - Rewrite your query for better retrieval
   - Search the vector store for relevant chunks
   - Fall back to web search if nothing relevant is found
   - Generate a grounded, cited answer
4. Toggle **🌐 Force Web Search** to always search the web regardless of local docs

---

## 📁 Project Structure

```
Gemini-RAG/
├── appX.py              # Main Streamlit app (Gemini + Agno + Qdrant)
├── llamalocal/
│   └── app.py           # Bonus: local RAG app using Ollama + LLaMA3
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── .gitignore           # Excludes .env from git
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **LLM** | Google Gemini (2.5-flash / 2.0-flash / 1.5-flash) |
| **Agent Framework** | [Agno](https://github.com/agno-agi/agno) |
| **Embeddings** | `models/gemini-embedding-001` |
| **Vector Store** | Qdrant (Cloud or in-memory fallback) |
| **Web Search** | [Exa AI](https://exa.ai/) |
| **Document Loading** | LangChain (PyPDF, WebBaseLoader) |
| **UI** | Streamlit |
| **Env Management** | python-dotenv |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

<div align="center">
  Made with ❤️ by <a href="https://github.com/harshaddhonde4">harshaddhonde4</a>
</div>
