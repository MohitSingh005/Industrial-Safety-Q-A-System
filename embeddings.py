import numpy as np
try:
    import faiss
except ImportError:
    faiss = None
    print("Warning: faiss not available. Vector search will be disabled.")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None
    print("Warning: sentence-transformers not available. Embeddings will be disabled.")

import pickle
import os
import logging
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", index_path: str = "faiss_index.bin"):
        self.model_name = model_name
        self.index_path = index_path
        self.embeddings_path = index_path.replace('.bin', '_embeddings.pkl')
        self.metadata_path = index_path.replace('.bin', '_metadata.pkl')
        
        # Initialize FAISS index
        self.index = None
        self.chunk_metadata = []
        self.model = None
        self.embedding_dim = 384  # Default dimension for all-MiniLM-L6-v2
        
        if SentenceTransformer is not None:
            # Load the sentence transformer model
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            # Load existing index if available
            self.load_index()
        else:
            logger.warning("SentenceTransformer not available. Embedding functionality disabled.")
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """Encode texts into embeddings."""
        if self.model is None:
            logger.error("Model not available. Cannot encode texts.")
            return np.zeros((len(texts), self.embedding_dim), dtype='float32')
        
        logger.info(f"Encoding {len(texts)} texts")
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.astype('float32')
    
    def build_index(self, chunks_data: List[Dict[str, Any]]):
        """Build FAISS index from chunk data."""
        texts = []
        metadata = []
        
        for doc in chunks_data:
            for i, chunk in enumerate(doc['chunks']):
                texts.append(chunk)
                metadata.append({
                    'filename': doc['filename'],
                    'title': doc['title'],
                    'url': doc['url'],
                    'chunk_index': i,
                    'chunk_id': len(texts) - 1  # Will be updated with database ID
                })
        
        if not texts:
            logger.error("No texts to encode")
            return
        
        # Generate embeddings
        embeddings = self.encode_texts(texts)
        
        # Build FAISS index
        if faiss is None:
            logger.error("FAISS not available. Cannot build index.")
            return
            
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to index
        self.index.add(embeddings)
        self.chunk_metadata = metadata
        
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
        
        # Save index and metadata
        self.save_index()
        
        return embeddings
    
    def add_to_index(self, texts: List[str], metadata: List[Dict[str, Any]]):
        """Add new texts to existing index."""
        if not texts:
            return
        
        # Generate embeddings
        embeddings = self.encode_texts(texts)
        
        # Initialize index if it doesn't exist
        if self.index is None:
            if faiss is None:
                logger.error("FAISS not available. Cannot add to index.")
                return
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.chunk_metadata = []
        
        # Normalize embeddings
        if faiss is not None:
            faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        self.chunk_metadata.extend(metadata)
        
        logger.info(f"Added {len(texts)} vectors to index. Total: {self.index.ntotal}")
        
        # Save updated index
        self.save_index()
    
    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Search for similar chunks using vector similarity."""
        if self.index is None or self.index.ntotal == 0:
            logger.warning("No index available for search")
            return []
        
        # Encode query
        if self.model is None:
            logger.error("Model not available. Cannot search.")
            return []
            
        query_embedding = self.model.encode([query], convert_to_numpy=True).astype('float32')
        if faiss is not None:
            faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunk_metadata):
                result = self.chunk_metadata[idx].copy()
                result['vector_score'] = float(score)
                results.append(result)
        
        return results
    
    def save_index(self):
        """Save FAISS index and metadata to disk."""
        if self.index is not None and faiss is not None:
            # Save FAISS index
            faiss.write_index(self.index, self.index_path)
            
            # Save metadata
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.chunk_metadata, f)
            
            logger.info(f"Saved index with {self.index.ntotal} vectors to {self.index_path}")
    
    def load_index(self):
        """Load FAISS index and metadata from disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path) and faiss is not None:
            try:
                # Load FAISS index
                self.index = faiss.read_index(self.index_path)
                
                # Load metadata
                with open(self.metadata_path, 'rb') as f:
                    self.chunk_metadata = pickle.load(f)
                
                logger.info(f"Loaded index with {self.index.ntotal} vectors from {self.index_path}")
                return True
            
            except Exception as e:
                logger.error(f"Error loading index: {str(e)}")
                self.index = None
                self.chunk_metadata = []
        
        return False
    
    def update_chunk_metadata(self, chunk_id_mapping: Dict[int, int]):
        """Update chunk metadata with database IDs."""
        for i, metadata in enumerate(self.chunk_metadata):
            if i in chunk_id_mapping:
                metadata['chunk_id'] = chunk_id_mapping[i]
        
        # Save updated metadata
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.chunk_metadata, f)
        
        logger.info("Updated chunk metadata with database IDs")
