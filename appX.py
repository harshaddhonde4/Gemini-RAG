import os
import tempfile
import time
from datetime import datetime
from typing import List
from dotenv import load_dotenv

# Load API keys from .env file (falls back silently if .env doesn't exist)
load_dotenv()

import streamlit as st
import google.generativeai as genai
import bs4
from agno.agent import Agent
from agno.models.google import Gemini
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_core.embeddings import Embeddings
from agno.tools.exa import ExaTools


class GeminiEmbedder(Embeddings):
    def __init__(self, model_name="models/gemini-embedding-001"):
        genai.configure(api_key=st.session_state.google_api_key)
        self.model = model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        batch_size = 10  # Smaller batches to avoid timeouts
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                embeddings.append(self.embed_query(text))
            if i + batch_size < len(texts):
                time.sleep(3)  # Pause between batches to avoid quota/timeout
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = genai.embed_content(
                    model=self.model,
                    content=text[:2000],  # Truncate long text to avoid timeouts
                    task_type="retrieval_document"
                )
                return response['embedding']
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # 5s, 10s, 15s
                    time.sleep(wait_time)
                else:
                    raise e


# Constants
COLLECTION_NAME = "gemini-thinking-agent-agno"

# Available Gemini models for the RAG agent
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
]

# Credentials loaded from environment variables (set in .env or your shell)
DEFAULT_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "")
DEFAULT_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
DEFAULT_EXA_API_KEY = os.getenv("EXA_API_KEY", "")

# Streamlit App Initialization
st.title("🤔 Agentic RAG with Gemini Thinking and Agno")

# Session State Initialization
if 'google_api_key' not in st.session_state:
    st.session_state.google_api_key = DEFAULT_GOOGLE_API_KEY
if 'qdrant_api_key' not in st.session_state:
    st.session_state.qdrant_api_key = DEFAULT_QDRANT_API_KEY
if 'qdrant_url' not in st.session_state:
    st.session_state.qdrant_url = DEFAULT_QDRANT_URL
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'processed_documents' not in st.session_state:
    st.session_state.processed_documents = []
if 'history' not in st.session_state:
    st.session_state.history = []
if 'exa_api_key' not in st.session_state:
    st.session_state.exa_api_key = DEFAULT_EXA_API_KEY
if 'use_web_search' not in st.session_state:
    st.session_state.use_web_search = False
if 'force_web_search' not in st.session_state:
    st.session_state.force_web_search = False
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = GEMINI_MODELS[0]
if 'similarity_threshold' not in st.session_state:
    st.session_state.similarity_threshold = 0.7


# Sidebar Configuration
st.sidebar.header("🔑 API Configuration")
google_api_key = st.sidebar.text_input("Google API Key", type="password", value=st.session_state.google_api_key)
qdrant_api_key = st.sidebar.text_input("Qdrant API Key", type="password", value=st.session_state.qdrant_api_key)
qdrant_url = st.sidebar.text_input("Qdrant URL",
                                 placeholder="https://your-cluster.cloud.qdrant.io:6333",
                                 value=st.session_state.qdrant_url)

# Clear Chat Button
if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.history = []
    st.rerun()

# Update session state
st.session_state.google_api_key = google_api_key
st.session_state.qdrant_api_key = qdrant_api_key
st.session_state.qdrant_url = qdrant_url

# Add in the sidebar configuration section, after the existing API inputs
st.sidebar.header("🌐 Web Search Configuration")
st.session_state.use_web_search = st.sidebar.checkbox("Enable Web Search Fallback", value=st.session_state.use_web_search)

if st.session_state.use_web_search:
    exa_api_key = st.sidebar.text_input(
        "Exa AI API Key",
        type="password",
        value=st.session_state.exa_api_key,
        help="Required for web search fallback when no relevant documents are found"
    )
    st.session_state.exa_api_key = exa_api_key

    # Optional domain filtering
    default_domains = ["arxiv.org", "wikipedia.org", "github.com", "medium.com"]
    custom_domains = st.sidebar.text_input(
        "Custom domains (comma-separated)",
        value=",".join(default_domains),
        help="Enter domains to search from, e.g.: arxiv.org,wikipedia.org"
    )
    search_domains = [d.strip() for d in custom_domains.split(",") if d.strip()]
else:
    search_domains = ["arxiv.org", "wikipedia.org", "github.com", "medium.com"]

# Model selector
st.sidebar.header("🤖 Model Configuration")
st.session_state.selected_model = st.sidebar.selectbox(
    "RAG Agent Model",
    options=GEMINI_MODELS,
    index=GEMINI_MODELS.index(st.session_state.selected_model),
    help="Choose the Gemini model for the main RAG agent. If you hit rate limits, try a smaller model."
)

# Add this to the sidebar configuration section
st.sidebar.header("🎯 Search Configuration")
st.session_state.similarity_threshold = st.sidebar.slider(
    "Document Similarity Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.7,
    help="Lower values will return more documents but might be less relevant. Higher values are more strict."
)


# ── Retry helper ──────────────────────────────────────────────────────────────
def retry_agent_call(agent_fn, *args, max_retries: int = 3, label: str = "agent"):
    """Call agent_fn(*args), automatically retrying on 429 rate-limit errors."""
    import re, json
    for attempt in range(max_retries):
        try:
            return agent_fn(*args)
        except Exception as e:
            err_str = str(e)
            # Parse retry delay from the error message if available
            delay = None
            try:
                # Try to extract retryDelay from JSON error body
                match = re.search(r'"retryDelay":\s*"(\d+)s"', err_str)
                if match:
                    delay = int(match.group(1))
            except Exception:
                pass

            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                if attempt < max_retries - 1:
                    wait = delay if delay else (2 ** attempt) * 10
                    placeholder = st.empty()
                    for remaining in range(wait, 0, -1):
                        placeholder.warning(
                            f"⏳ Rate limit hit on {label}. Retrying in {remaining}s "
                            f"(attempt {attempt + 1}/{max_retries})…"
                        )
                        time.sleep(1)
                    placeholder.empty()
                    continue
                else:
                    st.error(
                        f"❌ Rate limit exceeded for {label} after {max_retries} attempts. "
                        "Try again in a few minutes or switch to a different model in the sidebar."
                    )
                    return None
            raise  # Re-raise non-rate-limit errors
    return None


# Utility Functions
def init_qdrant():
    """Initialize Qdrant client with configured settings."""
    # Try cloud connection first
    if all([st.session_state.qdrant_api_key, st.session_state.qdrant_url]):
        try:
            client = QdrantClient(
                url=st.session_state.qdrant_url,
                api_key=st.session_state.qdrant_api_key,
                timeout=10
            )
            client.get_collections()  # Test connection
            return client
        except Exception:
            st.warning("⚠️ Cloud Qdrant unreachable. Using local in-memory storage instead.")

    # Fallback to in-memory Qdrant
    try:
        return QdrantClient(location=":memory:")
    except Exception as e:
        st.error(f"🔴 Qdrant connection failed: {str(e)}")
        return None


# Document Processing Functions
def process_pdf(file) -> List:
    """Process PDF file and add source metadata."""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(file.getvalue())
            loader = PyPDFLoader(tmp_file.name)
            documents = loader.load()

            # Add source metadata
            for doc in documents:
                doc.metadata.update({
                    "source_type": "pdf",
                    "file_name": file.name,
                    "timestamp": datetime.now().isoformat()
                })

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=2000,
                chunk_overlap=200
            )
            return text_splitter.split_documents(documents)
    except Exception as e:
        st.error(f"📄 PDF processing error: {str(e)}")
        return []


def process_web(url: str) -> List:
    """Process web URL and add source metadata."""
    try:
        loader = WebBaseLoader(
            web_paths=(url,),
            bs_kwargs=dict(
                parse_only=bs4.SoupStrainer(
                    name=["article", "main", "div", "section", "p", "h1", "h2", "h3", "h4", "h5", "h6"]
                )
            )
        )
        documents = loader.load()

        # Check if content was extracted
        if not documents or all(not doc.page_content.strip() for doc in documents):
            # Fallback: load without SoupStrainer filter
            loader = WebBaseLoader(web_paths=(url,))
            documents = loader.load()

        # Add source metadata
        for doc in documents:
            doc.metadata.update({
                "source_type": "url",
                "url": url,
                "timestamp": datetime.now().isoformat()
            })

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        return text_splitter.split_documents(documents)
    except Exception as e:
        st.error(f"🌐 Web processing error: {str(e)}")
        return []


# Vector Store Management
def create_vector_store(client, texts):
    """Create and initialize vector store with documents."""
    try:
        # Create collection if needed
        try:
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=3072,  # Gemini gemini-embedding-001 dimension
                    distance=Distance.COSINE
                )
            )
            st.success(f"📚 Created new collection: {COLLECTION_NAME}")
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise e

        # Initialize vector store
        vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=GeminiEmbedder()
        )

        # Add documents
        with st.spinner('📤 Uploading documents to Qdrant...'):
            vector_store.add_documents(texts)
            st.success("✅ Documents stored successfully!")
            return vector_store

    except Exception as e:
        st.error(f"🔴 Vector store error: {str(e)}")
        return None


def get_query_rewriter_agent() -> Agent:
    """Initialize a query rewriting agent."""
    return Agent(
        name="Query Rewriter",
        model=Gemini(id="gemini-2.0-flash"),  # flash not flash-lite — higher free-tier quota
        instructions="""You are an expert at reformulating questions to be more precise and detailed. 
        Your task is to:
        1. Analyze the user's question
        2. Rewrite it to be more specific and search-friendly
        3. Expand any acronyms or technical terms
        4. Return ONLY the rewritten query without any additional text or explanations
        
        Example 1:
        User: "What does it say about ML?"
        Output: "What are the key concepts, techniques, and applications of Machine Learning (ML) discussed in the context?"
        
        Example 2:
        User: "Tell me about transformers"
        Output: "Explain the architecture, mechanisms, and applications of Transformer neural networks in natural language processing and deep learning"
        """,
        markdown=True,
    )


def get_web_search_agent() -> Agent:
    """Initialize a web search agent."""
    return Agent(
        name="Web Search Agent",
        model=Gemini(id="gemini-2.0-flash"),
        tools=[ExaTools(
            api_key=st.session_state.exa_api_key,
            include_domains=search_domains,
            num_results=5
        )],
        instructions="""You are a web search expert. Your task is to:
        1. Search the web for relevant information about the query
        2. Compile and summarize the most relevant information
        3. Include sources in your response
        """,
        markdown=True,
    )


def get_rag_agent() -> Agent:
    """Initialize the main RAG agent."""
    return Agent(
        name="Gemini RAG Agent",
        model=Gemini(id=st.session_state.selected_model),  # user-selectable from sidebar
        instructions="""You are an Intelligent Agent specializing in providing accurate answers.
        
        When given context from documents:
        - Focus on information from the provided documents
        - Be precise and cite specific details
        
        When given web search results:
        - Clearly indicate that the information comes from web search
        - Synthesize the information clearly
        
        Always maintain high accuracy and clarity in your responses.
        """,
        markdown=True,
    )


def check_document_relevance(query: str, vector_store, threshold: float = 0.7) -> tuple[bool, List]:
    if not vector_store:
        return False, []

    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 5, "score_threshold": threshold}
    )
    docs = retriever.invoke(query)
    return bool(docs), docs


# Main Application Flow
if st.session_state.google_api_key:
    os.environ["GOOGLE_API_KEY"] = st.session_state.google_api_key
    genai.configure(api_key=st.session_state.google_api_key)

    qdrant_client = init_qdrant()

    # File/URL Upload Section
    st.sidebar.header("📁 Data Upload")
    uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
    web_url = st.sidebar.text_input("Or enter URL")

    # Process documents
    if uploaded_file:
        file_name = uploaded_file.name
        if file_name not in st.session_state.processed_documents:
            with st.spinner('Processing PDF...'):
                texts = process_pdf(uploaded_file)
                if texts and qdrant_client:
                    if st.session_state.vector_store:
                        st.session_state.vector_store.add_documents(texts)
                    else:
                        st.session_state.vector_store = create_vector_store(qdrant_client, texts)
                    st.session_state.processed_documents.append(file_name)
                    st.success(f"✅ Added PDF: {file_name}")

    if web_url:
        if web_url not in st.session_state.processed_documents:
            with st.spinner('Processing URL...'):
                texts = process_web(web_url)
                if texts and qdrant_client:
                    st.info(f"📝 Extracted {len(texts)} text chunks from URL")
                    if st.session_state.vector_store:
                        st.session_state.vector_store.add_documents(texts)
                    else:
                        st.session_state.vector_store = create_vector_store(qdrant_client, texts)
                    st.session_state.processed_documents.append(web_url)
                    st.success(f"✅ Added URL: {web_url}")
                elif not texts:
                    st.warning("⚠️ No content could be extracted from this URL. The site may require JavaScript or block scraping.")

    # Display sources in sidebar
    if st.session_state.processed_documents:
        st.sidebar.header("📚 Processed Sources")
        for source in st.session_state.processed_documents:
            if source.endswith('.pdf'):
                st.sidebar.text(f"📄 {source}")
            else:
                st.sidebar.text(f"🌐 {source}")

    # Chat Interface
    chat_col, toggle_col = st.columns([0.9, 0.1])

    with chat_col:
        prompt = st.chat_input("Ask about your documents...")

    with toggle_col:
        st.session_state.force_web_search = st.toggle('🌐', help="Force web search")

    if prompt:
        st.session_state.history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        # Step 1: Rewrite the query
        with st.spinner("🤔 Reformulating query..."):
            try:
                query_rewriter = get_query_rewriter_agent()
                result = retry_agent_call(
                    lambda q: query_rewriter.run(q).content,
                    prompt,
                    label="Query Rewriter"
                )
                if result and "error" not in str(result).lower()[:20]:
                    rewritten_query = result
                else:
                    rewritten_query = prompt

                with st.expander("🔄 See rewritten query"):
                    st.write(f"Original: {prompt}")
                    st.write(f"Rewritten: {rewritten_query}")
            except Exception:
                st.warning("⚠️ Query rewriting skipped. Using original query.")
                rewritten_query = prompt

        # Step 2: Choose search strategy
        context = ""
        docs = []
        if not st.session_state.force_web_search and st.session_state.vector_store:
            # First try with threshold, then fallback to plain similarity
            retriever = st.session_state.vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": 5,
                    "score_threshold": st.session_state.similarity_threshold
                }
            )
            docs = retriever.invoke(rewritten_query)
            
            # If no docs found with threshold, try plain similarity search
            if not docs:
                retriever = st.session_state.vector_store.as_retriever(
                    search_kwargs={"k": 3}
                )
                docs = retriever.invoke(rewritten_query)

            if docs:
                context = "\n\n".join([d.page_content for d in docs])
                st.info(f"📊 Found {len(docs)} relevant documents")
            elif st.session_state.use_web_search:
                st.info("🔄 No relevant documents found in database, falling back to web search...")

        # Step 3: Web search fallback
        if (st.session_state.force_web_search or not context) and st.session_state.use_web_search and st.session_state.exa_api_key:
            with st.spinner("🔍 Searching the web..."):
                try:
                    web_search_agent = get_web_search_agent()
                    web_results = retry_agent_call(
                        lambda q: web_search_agent.run(q).content,
                        rewritten_query,
                        label="Web Search Agent"
                    )
                    if web_results:
                        context = f"Web Search Results:\n{web_results}"
                        if st.session_state.force_web_search:
                            st.info("ℹ️ Using web search as requested via toggle.")
                        else:
                            st.info("ℹ️ Using web search as fallback since no relevant documents were found.")
                except Exception as e:
                    st.error(f"❌ Web search error: {str(e)}")

        # Step 4: Generate response
        with st.spinner(f"🤖 Thinking ({st.session_state.selected_model})…"):
            try:
                rag_agent = get_rag_agent()

                if context:
                    full_prompt = f"""Context: {context}

Original Question: {prompt}
Rewritten Question: {rewritten_query}

Please provide a comprehensive answer based on the available information."""
                else:
                    full_prompt = f"Original Question: {prompt}\nRewritten Question: {rewritten_query}"
                    st.info("ℹ️ No relevant information found in documents or web search.")

                response = retry_agent_call(
                    lambda p: rag_agent.run(p),
                    full_prompt,
                    label=f"RAG Agent ({st.session_state.selected_model})"
                )

                st.session_state.history.append({
                    "role": "assistant",
                    "content": response.content
                })

                with st.chat_message("assistant"):
                    st.write(response.content)

                    if not st.session_state.force_web_search and 'docs' in locals() and docs:
                        with st.expander("🔍 See document sources"):
                            for i, doc in enumerate(docs, 1):
                                source_type = doc.metadata.get("source_type", "unknown")
                                source_icon = "📄" if source_type == "pdf" else "🌐"
                                source_name = doc.metadata.get("file_name" if source_type == "pdf" else "url", "unknown")
                                st.write(f"{source_icon} Source {i} from {source_name}:")
                                st.write(f"{doc.page_content[:200]}...")

            except Exception as e:
                st.error(f"❌ Error generating response: {str(e)}")

else:
    st.warning("⚠️ Please enter your Google API Key to continue")