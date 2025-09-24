import logging
from typing import List, Dict, Any, Optional
from database import DocumentDatabase
from embeddings import EmbeddingManager
from reranker import HybridReranker, LearnedReranker, AnswerGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SearchEngine:
    def __init__(self, db_path: str = "documents.db", 
                 embedding_model: str = "all-MiniLM-L6-v2",
                 confidence_threshold: float = 0.3,
                 auto_ingest: bool = True):
        
        self.db = DocumentDatabase(db_path)
        self.embedding_manager = EmbeddingManager(embedding_model)
        self.hybrid_reranker = HybridReranker()
        self.learned_reranker = LearnedReranker()
        self.answer_generator = AnswerGenerator(confidence_threshold)
        
        # Auto-ingest documents if database is empty
        if auto_ingest and self.db.get_total_chunks() == 0:
            self.ingest_documents()
        
        logger.info("SearchEngine initialized")
    
    def search_baseline(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Perform baseline vector similarity search with FTS fallback."""
        # Try vector search first
        vector_results = self.embedding_manager.search(query, k)
        
        if vector_results:  # Vector search worked
            # Get full chunk details from database
            chunk_ids = [result['chunk_id'] for result in vector_results if 'chunk_id' in result]
            chunks = self.db.get_chunks_by_ids(chunk_ids)
            
            # Merge vector scores with chunk data
            chunk_map = {chunk['id']: chunk for chunk in chunks}
            
            results = []
            for vector_result in vector_results:
                chunk_id = vector_result.get('chunk_id')
                if chunk_id in chunk_map:
                    chunk_data = chunk_map[chunk_id].copy()
                    chunk_data['vector_score'] = vector_result['vector_score']
                    chunk_data['chunk_id'] = chunk_id
                    results.append(chunk_data)
            
            logger.info(f"Baseline search returned {len(results)} results from vector search")
            return results
        
        else:  # Fall back to FTS search
            logger.info("Vector search unavailable, falling back to FTS search")
            fts_results = self.db.search_fts(query, k)
            
            # Add vector_score=0 for consistency
            for result in fts_results:
                result['vector_score'] = 0.0
                result['chunk_id'] = result['id']
            
            logger.info(f"Baseline search returned {len(fts_results)} results from FTS fallback")
            return fts_results
    
    def search_hybrid(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Perform hybrid search with reranking and FTS fallback."""
        # Get vector search results
        vector_results = self.embedding_manager.search(query, k * 2)  # Get more for reranking
        
        # Get BM25 search results
        bm25_results = self.db.search_fts(query, k * 2)
        
        if vector_results:  # Vector search available
            # Get full chunk details for vector results
            vector_chunk_ids = [result['chunk_id'] for result in vector_results if 'chunk_id' in result]
            vector_chunks = self.db.get_chunks_by_ids(vector_chunk_ids)
            
            # Merge vector scores with chunk data
            vector_chunk_map = {chunk['id']: chunk for chunk in vector_chunks}
            vector_results_with_data = []
            
            for vector_result in vector_results:
                chunk_id = vector_result.get('chunk_id')
                if chunk_id in vector_chunk_map:
                    chunk_data = vector_chunk_map[chunk_id].copy()
                    chunk_data['vector_score'] = vector_result['vector_score']
                    chunk_data['chunk_id'] = chunk_id
                    vector_results_with_data.append(chunk_data)
            
            # Rerank using hybrid approach
            reranked_results = self.hybrid_reranker.rerank(query, vector_results_with_data, bm25_results)
            
            # Return top k
            results = reranked_results[:k]
            logger.info(f"Hybrid search returned {len(results)} results")
            return results
        
        else:  # Fall back to pure FTS
            logger.info("Vector search unavailable, using pure FTS for hybrid search")
            # Add vector_score=0 for consistency and use BM25 score as hybrid score
            for result in bm25_results:
                result['vector_score'] = 0.0
                result['chunk_id'] = result['id']
                result['hybrid_score'] = result.get('bm25_score', 0.0)
            
            # Sort by BM25 score and return top k
            bm25_results.sort(key=lambda x: x.get('bm25_score', 0.0), reverse=True)
            results = bm25_results[:k]
            
            logger.info(f"Hybrid search returned {len(results)} results from FTS fallback")
            return results
    
    def search_learned(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Perform search with learned reranking."""
        # Start with baseline results
        baseline_results = self.search_baseline(query, k * 2)
        
        if not self.learned_reranker.is_trained:
            logger.warning("Learned reranker not trained, falling back to baseline")
            return baseline_results[:k]
        
        # Rerank using learned model
        reranked_results = self.learned_reranker.rerank(query, baseline_results)
        
        # Return top k
        results = reranked_results[:k]
        logger.info(f"Learned search returned {len(results)} results")
        return results
    
    def ask(self, query: str, k: int = 10, mode: str = "hybrid") -> Dict[str, Any]:
        """Ask a question and get an answer with citations."""
        logger.info(f"Processing question: '{query}' with mode: {mode}")
        
        # Perform search based on mode
        if mode == "baseline":
            contexts = self.search_baseline(query, k)
        elif mode == "learned":
            contexts = self.search_learned(query, k)
        else:  # hybrid
            contexts = self.search_hybrid(query, k)
        
        # Generate answer
        result = self.answer_generator.generate_answer(query, contexts, mode)
        
        if result is None:
            result = {
                'answer': None,
                'reasoning': 'Failed to generate answer',
                'confidence': 0.0,
                'citations': []
            }
        
        # Add metadata
        result['contexts'] = contexts
        result['reranker_used'] = mode
        result['total_contexts'] = len(contexts)
        
        logger.info(f"Answer generated with confidence: {result['confidence']:.3f}")
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get search engine statistics."""
        total_chunks = self.db.get_total_chunks()
        index_size = 0
        if self.embedding_manager.index is not None:
            index_size = self.embedding_manager.index.ntotal
        
        return {
            'total_chunks': total_chunks,
            'index_size': index_size,
            'is_learned_trained': self.learned_reranker.is_trained,
            'embedding_model': self.embedding_manager.model_name
        }
    
    def ingest_documents(self, pdf_directory: str = "pdfs", sources_file: str = "sources.json"):
        """Ingest documents from directory into the search system."""
        from pdf_processor import PDFProcessor
        from config import CHUNK_SIZE, CHUNK_OVERLAP
        
        logger.info("Starting document ingestion...")
        
        # Process documents
        processor = PDFProcessor(CHUNK_SIZE, CHUNK_OVERLAP)
        docs = processor.process_pdfs(pdf_directory, sources_file)
        
        if not docs:
            logger.warning("No documents to ingest")
            return
        
        # Insert documents and chunks into database
        chunk_id_mapping = {}
        all_texts = []
        all_metadata = []
        
        for doc in docs:
            doc_id = self.db.insert_document(
                doc['filename'], doc['title'], doc['url'], doc['content']
            )
            
            for i, chunk in enumerate(doc['chunks']):
                chunk_id = self.db.insert_chunk(doc_id, i, chunk, 0)
                
                chunk_id_mapping[len(all_texts)] = chunk_id
                all_texts.append(chunk)
                all_metadata.append({
                    'filename': doc['filename'],
                    'title': doc['title'],
                    'url': doc['url'],
                    'chunk_index': i,
                    'chunk_id': chunk_id
                })
        
        # Build embeddings if available
        if all_texts:
            self.embedding_manager.add_to_index(all_texts, all_metadata)
            self.embedding_manager.update_chunk_metadata(chunk_id_mapping)
        
        logger.info(f"Ingested {len(docs)} documents with {len(all_texts)} chunks")
