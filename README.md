# 🦙 LlamaLocal with RAG — Chat with Any Webpage

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=for-the-badge&logo=llama&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A fully local, privacy-first RAG (Retrieval-Augmented Generation) app that lets you chat with any webpage — powered by Llama 3.2 running on your own machine via Ollama.**

[🚀 Quick Start](#-quick-start) • [📖 How It Works](#-how-it-works) • [🛠️ Tech Stack](#%EF%B8%8F-tech-stack) • [🖥️ Usage](#%EF%B8%8F-usage)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔒 **100% Local & Private** | No API keys needed. Everything runs on your machine. |
| 🌐 **Chat with Any Webpage** | Point it to any URL — docs, articles, blogs — and ask questions. |
| 🧠 **RAG Architecture** | Retrieves only the most relevant content before sending to the LLM. |
| ⚡ **Llama 3.2 (3B)** | Fast, efficient model that runs comfortably on consumer hardware. |
| 💬 **Persistent Chat History** | Maintains conversation history within a session. |
| 🗂️ **Per-URL Vector Stores** | Each URL gets its own isolated ChromaDB collection — no data mixing. |
| 🔄 **Reset Anytime** | Instantly clear context and start fresh with any new webpage. |

---

## 🛠️ Tech Stack

```
┌──────────────────────────────────────────────────────────┐
│                    User Interface                         │
│                   Streamlit (Python)                      │
└───────────────────────┬──────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────┐
│                  RAG Pipeline (LangChain)                 │
│                                                          │
│  WebBaseLoader → RecursiveCharacterTextSplitter          │
│        → OllamaEmbeddings → ChromaDB → Retriever        │
└───────────────────────┬──────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────┐
│               Local LLM (Ollama)                         │
│               Model: llama3.2:3b                         │
│               Endpoint: http://127.0.0.1:11434           │
└──────────────────────────────────────────────────────────┘
```

| Layer | Technology | Purpose |
|---|---|---|
| 🖥️ UI | `Streamlit` | Interactive web interface |
| 🔗 Orchestration | `LangChain` | RAG pipeline management |
| 📄 Document Loading | `WebBaseLoader` | Fetch & parse webpage content |
| ✂️ Text Splitting | `RecursiveCharacterTextSplitter` | Chunk documents (500 chars, 50 overlap) |
| 🧬 Embeddings | `OllamaEmbeddings` | Convert text chunks to vectors locally |
| 🗄️ Vector Store | `ChromaDB` | Store and retrieve document embeddings |
| 🦙 LLM | `ChatOllama (llama3.2:3b)` | Generate answers using retrieved context |

---

## 📖 How It Works

RAG (Retrieval-Augmented Generation) is a technique that enhances LLM responses by injecting relevant external content into the prompt. Here's the full pipeline:

```
  User inputs a URL
        │
        ▼
  ┌─────────────────┐
  │  WebBaseLoader  │  ──► Fetches the entire webpage HTML and parses text
  └────────┬────────┘
           │
           ▼
  ┌──────────────────────────┐
  │ RecursiveCharacterTextSplitter │  ──► Splits into 500-char chunks with 50-char overlap
  └────────────┬─────────────┘
               │
               ▼
  ┌────────────────────┐
  │  OllamaEmbeddings  │  ──► Each chunk → embedding vector (via Llama locally)
  └──────────┬─────────┘
             │
             ▼
  ┌──────────────────┐
  │    ChromaDB      │  ──► Stores vectors in a unique collection per URL
  └──────────────────┘

  User asks a question
        │
        ▼
  ┌──────────────────┐
  │   Retriever      │  ──► Finds the top-k most relevant chunks via similarity search
  └──────────┬───────┘
             │
             ▼
  ┌──────────────────┐
  │   ChatOllama     │  ──► LLM answers using: "Question + Retrieved Context"
  └──────────┬───────┘
             │
             ▼
        Answer shown in chat UI
```

### Key Design Decisions

- **Unique collection per URL**: Each URL gets a hash-based ChromaDB collection name (`web_<hash>`), ensuring no cross-contamination between different webpages.
- **Chunking strategy**: 500-character chunks with 50-character overlap preserves context boundaries.
- **Local-first**: Both the embedding model and the LLM run via Ollama — zero data leaves your machine.

---

## 📦 Prerequisites

Before running the app, ensure you have the following installed:

### 1. 🐍 Python 3.10+
```bash
python --version
```

### 2. 🦙 Ollama
Install from [https://ollama.com/download](https://ollama.com/download)

```bash
# Verify installation
ollama --version
```

### 3. 📥 Pull the Llama 3.2 model
```bash
ollama pull llama3.2:3b
```

---

## 🚀 Quick Start

### Step 1 — Clone the Repository
```bash
git clone https://github.com/harshaddhonde4/llamalocalwithRAG.git
cd llamalocalwithRAG
```

### Step 2 — Create a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# or
venv\Scripts\activate           # Windows
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Start Ollama Server
```bash
ollama serve
```
> 💡 Keep this running in a separate terminal window.

### Step 5 — Launch the App
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501** 🎉

---

## 🖥️ Usage

1. **Enter a URL** — Paste any public webpage URL into the input box (e.g., a Wikipedia article, documentation page, or news article).

2. **Click "Load Webpage"** — The app will:
   - Fetch and parse the webpage
   - Split the content into chunks
   - Generate embeddings using Llama locally
   - Store everything in a ChromaDB vector store

3. **Start Chatting** — Ask any question about the webpage content in the chat input.

4. **Use the Sidebar** to:
   - View current model & endpoint info
   - Clear chat history
   - Clear everything and load a new URL

### 📸 Example Flow

```
URL: https://en.wikipedia.org/wiki/Retrieval-augmented_generation

Q: "What is RAG and why was it introduced?"
A: "RAG (Retrieval-Augmented Generation) was introduced to address the 
    limitations of large language models that have a fixed knowledge 
    cutoff. It combines a retrieval mechanism with a generative model..."
```

---

## 📁 Project Structure

```
llamalocalwithRAG/
│
├── app.py              # Main Streamlit application with full RAG pipeline
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚙️ Configuration

You can easily modify these constants at the top of `app.py`:

```python
ollama_endpoint = "http://127.0.0.1:11434"   # Ollama server URL
ollama_model    = "llama3.2:3b"               # Model to use
```

### Available Ollama Models

| Model | Size | Speed | Best For |
|---|---|---|---|
| `llama3.2:3b` | ~2 GB | ⚡ Fast | Default, low-resource machines |
| `llama3.2:8b` | ~5 GB | 🚀 Good | Better accuracy |
| `llama3.1:8b` | ~5 GB | 🚀 Good | More capable reasoning |
| `mistral:7b` | ~4 GB | 🚀 Good | Alternative option |

To swap models, change `ollama_model` and pull the model first:
```bash
ollama pull llama3.2:8b
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `Connection refused` on Ollama | Run `ollama serve` in a terminal |
| `Model not found` error | Run `ollama pull llama3.2:3b` |
| Slow responses | Try a smaller model or reduce `chunk_size` |
| `ChromaDB` collection errors | Click "Clear All & Start Fresh" in sidebar |
| Webpage not loading | Ensure the URL is publicly accessible (no auth required) |

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Open issues for bugs or feature requests
- Submit pull requests with improvements
- Share your use cases and feedback

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [Ollama](https://ollama.com) — For making local LLM inference incredibly easy
- [LangChain](https://langchain.com) — For the powerful RAG framework
- [Streamlit](https://streamlit.io) — For the fast, beautiful UI framework
- [ChromaDB](https://trychroma.com) — For the lightweight, embedded vector store
- [Krish Naik](https://github.com/krishnaik06) — For inspiration on AI/ML project design

---

<div align="center">

**Built with ❤️ using local AI — no cloud, no cost, no compromise on privacy.**

⭐ Star this repo if you found it useful!

</div>
