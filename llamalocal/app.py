import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama

st.title("Chat with Webpage 🌐")
st.caption("This app allows you to chat with a webpage using local llama3 and RAG")

# Connect to Ollama
ollama_endpoint = "http://127.0.0.1:11434"
ollama_model = "llama3.2:3b"

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'current_url' not in st.session_state:
    st.session_state.current_url = None

# Get the webpage URL from the user
webpage_url = st.text_input("Enter Webpage URL", placeholder="https://example.com")

# Button to load webpage (prevents reloading on every input)
if st.button("Load Webpage") and webpage_url:
    try:
        with st.spinner("Loading and processing webpage..."):
            # IMPORTANT: Clear old vectorstore to prevent mixing data
            st.session_state.vectorstore = None
            st.session_state.chat_history = []
            
            # 1. Load the data
            loader = WebBaseLoader(webpage_url)
            docs = loader.load()
            
            # 2. Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500, 
                chunk_overlap=50
            )
            splits = text_splitter.split_documents(docs)
            
            # 3. Create embeddings and vector store with unique collection
            embeddings = OllamaEmbeddings(model=ollama_model, base_url=ollama_endpoint)
            st.session_state.vectorstore = Chroma.from_documents(
                documents=splits, 
                embedding=embeddings,
                collection_name=f"web_{abs(hash(webpage_url))}"  # Unique per URL
            )
            st.session_state.current_url = webpage_url
            
            st.success(f"✅ Loaded {len(splits)} chunks from {webpage_url}")
            
    except Exception as e:
        st.error(f"❌ Error loading webpage: {str(e)}")
        st.info("Make sure:\n- The URL is valid\n- Ollama is running (`ollama serve`)\n- You have the llama3.2:3b model (`ollama pull llama3.2:3b`)")

# Only show chat interface if webpage is loaded
if st.session_state.vectorstore is not None:
    st.divider()
    st.subheader(f"💬 Chat about: {st.session_state.current_url}")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the webpage"):
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # RAG chain
                    retriever = st.session_state.vectorstore.as_retriever()
                    retrieved_docs = retriever.invoke(prompt)
                    
                    # Combine context
                    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
                    
                    # Call LLM
                    ollama = ChatOllama(model=ollama_model, base_url=ollama_endpoint)
                    formatted_prompt = f"Question: {prompt}\n\nContext: {context}"
                    response = ollama.invoke([('human', formatted_prompt)])
                    
                    answer = response.content.strip()
                    st.write(answer)
                    
                    # Add assistant response to chat history
                    st.session_state.chat_history.append({
                        "role": "assistant", 
                        "content": answer
                    })
                    
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

else:
    st.info("👆 Enter a URL and click 'Load Webpage' to start chatting")

# Sidebar with info
with st.sidebar:
    st.header("ℹ️ Information")
    st.write(f"**Model:** {ollama_model}")
    st.write(f"**Endpoint:** {ollama_endpoint}")
    
    if st.session_state.vectorstore:
        st.success("✅ Webpage loaded")
        st.caption(f"📄 {st.session_state.current_url}")
    else:
        st.warning("⚠️ No webpage loaded")
    
    st.divider()
    st.subheader("📋 Requirements")
    st.code("ollama serve", language="bash")
    st.code("ollama pull llama3.2:3b", language="bash")
    
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
    
    if st.button("🗑️ Clear All & Start Fresh"):
        st.session_state.vectorstore = None
        st.session_state.chat_history = []
        st.session_state.current_url = None
        st.rerun()