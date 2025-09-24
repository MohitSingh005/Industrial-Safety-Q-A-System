import streamlit as st
import requests
import json
import os
import threading
import time
from typing import Dict, Any, List
import pandas as pd

# Import local modules
from pdf_processor import PDFProcessor
from database import DocumentDatabase
from embeddings import EmbeddingManager
from search import SearchEngine
from config import *

# Configure Streamlit page
st.set_page_config(
    page_title="Industrial Safety Q&A",
    page_icon="🏭",
    layout="wide"
)

# Initialize session state
if 'search_engine' not in st.session_state:
    st.session_state.search_engine = None
if 'is_initialized' not in st.session_state:
    st.session_state.is_initialized = False
if 'api_server' not in st.session_state:
    st.session_state.api_server = None

def initialize_system():
    """Initialize the document processing and search system."""
    if st.session_state.is_initialized:
        return st.session_state.search_engine
    
    with st.spinner("Initializing system..."):
        # Check if database exists and has data
        db = DocumentDatabase()
        total_chunks = db.get_total_chunks()
        
        if total_chunks == 0:
            st.info("No documents found in database. Please process PDFs first.")
            
            # Check if PDF directory exists
            if not os.path.exists(PDF_DIRECTORY):
                st.error(f"PDF directory '{PDF_DIRECTORY}' not found. Please create it and add PDF files.")
                st.stop()
            
            # Check if sources.json exists
            if not os.path.exists(SOURCES_FILE):
                st.error(f"Sources file '{SOURCES_FILE}' not found. Please create it with document metadata.")
                st.stop()
            
            # Process PDFs
            with st.spinner("Processing PDF documents..."):
                processor = PDFProcessor(CHUNK_SIZE, CHUNK_OVERLAP)
                docs = processor.process_pdfs(PDF_DIRECTORY, SOURCES_FILE)
                
                if not docs:
                    st.error("No PDFs could be processed.")
                    st.stop()
                
                # Store in database and build embeddings
                embedding_manager = EmbeddingManager(EMBEDDING_MODEL)
                
                chunk_id_mapping = {}
                all_texts = []
                all_metadata = []
                
                for doc in docs:
                    doc_id = db.insert_document(
                        doc['filename'], doc['title'], doc['url'], doc['content']
                    )
                    
                    for i, chunk in enumerate(doc['chunks']):
                        chunk_id = db.insert_chunk(doc_id, i, chunk, 0)  # embedding_id will be updated
                        
                        chunk_id_mapping[len(all_texts)] = chunk_id
                        all_texts.append(chunk)
                        all_metadata.append({
                            'filename': doc['filename'],
                            'title': doc['title'],
                            'url': doc['url'],
                            'chunk_index': i,
                            'chunk_id': chunk_id
                        })
                
                # Build embeddings
                embedding_manager.add_to_index(all_texts, all_metadata)
                embedding_manager.update_chunk_metadata(chunk_id_mapping)
                
                st.success(f"Processed {len(docs)} documents with {len(all_texts)} chunks")
        
        # Initialize search engine
        search_engine = SearchEngine()
        st.session_state.search_engine = search_engine
        st.session_state.is_initialized = True
        
        return search_engine

def start_api_server():
    """Start the Flask API server in a separate thread."""
    if st.session_state.api_server is None:
        def run_api():
            os.system(f"python api.py")
        
        api_thread = threading.Thread(target=run_api, daemon=True)
        api_thread.start()
        st.session_state.api_server = api_thread
        
        # Wait a moment for server to start
        time.sleep(2)

def test_api_endpoint(query: str, k: int = 5, mode: str = "hybrid") -> Dict[str, Any]:
    """Test the API endpoint with a query."""
    try:
        response = requests.post(
            f"http://localhost:{API_PORT}/ask",
            json={"q": query, "k": k, "mode": mode},
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API returned status {response.status_code}"}
    
    except Exception as e:
        return {"error": str(e)}

def display_results(results: Dict[str, Any], mode_name: str):
    """Display search results in a formatted way."""
    st.subheader(f"Results ({mode_name})")
    
    if results.get('answer'):
        st.success("**Answer:** " + results['answer'])
        st.info(f"**Confidence:** {results['confidence']:.3f} | **Reasoning:** {results['reasoning']}")
    else:
        st.warning("**No Answer Generated**")
        st.info(f"**Reasoning:** {results.get('reasoning', 'Unknown')}")
    
    # Display citations
    if results.get('citations'):
        st.write("**Citations:**")
        for i, citation in enumerate(results['citations']):
            with st.expander(f"Citation {i+1}: {citation['source']} (Score: {citation['score']:.3f})"):
                st.write(citation['text'])
                if citation['url']:
                    st.write(f"**Source:** {citation['url']}")
    
    # Display all contexts
    if results.get('contexts'):
        st.write("**All Retrieved Contexts:**")
        for i, context in enumerate(results['contexts']):
           with st.expander(
           f"Context {i+1}: {context.get('source', 'Unknown')} (Score: {context.get('score', 0):.3f})"):

                st.write(context['content'])

def run_comparison_test():
    """Run comparison between different search modes."""
    st.header("Search Method Comparison")
    
    test_queries = [
        "What are the safety requirements for industrial machinery?",
        "How should hazardous materials be stored?",
        "What are the emergency procedures for chemical spills?",
        "What personal protective equipment is required?",
        "How often should safety equipment be inspected?",
        "What are the lockout tagout procedures?",
        "How should work areas be ventilated?",
        "What training is required for safety personnel?"
    ]
    
    query = st.selectbox("Select a test query:", test_queries)
    
    if st.button("Run Comparison"):
        search_engine = st.session_state.search_engine
        
        if not search_engine:
            st.error("Search engine not initialized")
            return
        
        # Run all three modes
        modes = ["baseline", "hybrid", "learned"]
        results = {}
        
        for mode in modes:
            with st.spinner(f"Running {mode} search..."):
                results[mode] = search_engine.ask(query, k=5, mode=mode)
        
        # Display comparison
        cols = st.columns(3)
        
        for i, mode in enumerate(modes):
            with cols[i]:
                display_results(results[mode], mode.title())

def main():
    st.title("🏭 Industrial Safety Document Q&A")
    st.write("A question-answering service with similarity search and reranking over industrial safety PDFs")
    
    # Initialize system
    search_engine = initialize_system()
    
    if not search_engine:
        st.error("Failed to initialize search engine")
        return
    
    # Display system stats
    stats = search_engine.get_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Chunks", stats['total_chunks'])
    with col2:
        st.metric("Index Size", stats['index_size'])
    with col3:
        st.metric("Embedding Model", stats['embedding_model'])
    with col4:
        st.metric("Learned Trained", "Yes" if stats['is_learned_trained'] else "No")
    
    # Main interface tabs
    tab1, tab2, tab3 = st.tabs(["Ask Questions", "Compare Methods", "API Testing"])
    
    with tab1:
        st.header("Ask a Question")
        
        # Question input
        question = st.text_input("Enter your question about industrial safety:")
        
        # Search parameters
        col1, col2 = st.columns(2)
        with col1:
            mode = st.selectbox("Search Mode:", ["hybrid", "baseline", "learned"])
        with col2:
            k = st.slider("Number of results:", min_value=1, max_value=20, value=5)
        
        if st.button("Ask Question") and question:
            with st.spinner("Searching for answer..."):
                result = search_engine.ask(question, k=k, mode=mode)
                display_results(result, mode.title())
    
    with tab2:
        run_comparison_test()
    
    with tab3:
        st.header("API Testing")
        st.write("Test the Flask API endpoint")
        
        # Start API server
        if st.button("Start API Server"):
            start_api_server()
            st.success("API server starting... (may take a few seconds)")
        
        # API testing interface
        api_query = st.text_input("API Query:")
        api_mode = st.selectbox("API Mode:", ["hybrid", "baseline", "learned"], key="api_mode")
        api_k = st.slider("API Results:", min_value=1, max_value=20, value=5, key="api_k")
        
        if st.button("Test API") and api_query:
            with st.spinner("Testing API..."):
                api_result = test_api_endpoint(api_query, api_k, api_mode)
                
                if "error" in api_result:
                    st.error(f"API Error: {api_result['error']}")
                else:
                    st.success("API Response received!")
                    st.json(api_result)
        
        # Example curl commands
        st.subheader("Example curl commands:")
        
        easy_curl = f'''curl -X POST http://localhost:{API_PORT}/ask \\
  -H "Content-Type: application/json" \\
  -d '{{"q": "What safety equipment is required?", "k": 5, "mode": "hybrid"}}'
'''
        
        tricky_curl = f'''curl -X POST http://localhost:{API_PORT}/ask \\
  -H "Content-Type: application/json" \\
  -d '{{"q": "How do quantum mechanics affect industrial safety protocols?", "k": 5, "mode": "hybrid"}}'
'''
        
        st.code(easy_curl, language="bash")
        st.code(tricky_curl, language="bash")

if __name__ == "__main__":
    main()
