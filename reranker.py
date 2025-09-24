import numpy as np
import logging
from typing import List, Dict, Any, Optional
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
except ImportError:
    TfidfVectorizer = None
    LogisticRegression = None
    StandardScaler = None
    print("Warning: scikit-learn not available. Learned reranking will be disabled.")
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridReranker:
    def __init__(self, vector_weight: float = 0.7, bm25_weight: float = 0.3):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        logger.info(f"Initialized HybridReranker with vector_weight={vector_weight}, bm25_weight={bm25_weight}")
    
    def rerank(self, query: str, vector_results: List[Dict[str, Any]], 
               bm25_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank results using hybrid scoring."""
        
        # Create a mapping of chunk_id to results
        vector_map = {result['chunk_id']: result for result in vector_results}
        bm25_map = {result['id']: result for result in bm25_results}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(vector_map.keys()) | set(bm25_map.keys())
        
        reranked_results = []
        
        for chunk_id in all_chunk_ids:
            vector_result = vector_map.get(chunk_id)
            bm25_result = bm25_map.get(chunk_id)
            
            # Get scores (normalize to [0, 1])
            vector_score = 0.0
            bm25_score = 0.0
            
            if vector_result:
                vector_score = max(0.0, vector_result.get('vector_score', 0.0))
            
            if bm25_result:
                bm25_score = min(1.0, max(0.0, bm25_result.get('bm25_score', 0.0) / 10.0))  # Normalize BM25
            
            # Calculate hybrid score
            hybrid_score = (self.vector_weight * vector_score + 
                          self.bm25_weight * bm25_score)
            
            # Use the result with more complete information
            result = vector_result or bm25_result
            if result:
                result = result.copy()
                result['hybrid_score'] = hybrid_score
                result['vector_score'] = vector_score
                result['bm25_score'] = bm25_score
                reranked_results.append(result)
        
        # Sort by hybrid score
        reranked_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        logger.info(f"Reranked {len(reranked_results)} results")
        return reranked_results

class LearnedReranker:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.is_trained = False
        
        if LogisticRegression is not None and StandardScaler is not None:
            self.model = LogisticRegression(random_state=42)
            self.scaler = StandardScaler()
            logger.info("Initialized LearnedReranker")
        else:
            logger.warning("Scikit-learn not available. Learned reranking disabled.")
    
    def extract_features(self, query: str, results: List[Dict[str, Any]]) -> np.ndarray:
        """Extract features for learning to rank."""
        features = []
        
        query_lower = query.lower()
        query_words = set(re.findall(r'\w+', query_lower))
        
        for result in results:
            content = result.get('content', '').lower()
            title = result.get('title', '').lower()
            
            # Feature 1: Vector similarity score
            vector_score = result.get('vector_score', 0.0)
            
            # Feature 2: BM25 score
            bm25_score = result.get('bm25_score', 0.0)
            
            # Feature 3: Query words in content (ratio)
            content_words = set(re.findall(r'\w+', content))
            query_overlap = len(query_words & content_words) / max(len(query_words), 1)
            
            # Feature 4: Query words in title (ratio)
            title_words = set(re.findall(r'\w+', title))
            title_overlap = len(query_words & title_words) / max(len(query_words), 1)
            
            # Feature 5: Content length (normalized)
            content_length = min(1.0, len(content) / 1000.0)
            
            # Feature 6: Exact phrase match
            phrase_match = 1.0 if query_lower in content else 0.0
            
            features.append([
                vector_score,
                bm25_score,
                query_overlap,
                title_overlap,
                content_length,
                phrase_match
            ])
        
        return np.array(features)
    
    def create_training_data(self, training_queries: List[Dict[str, Any]]) -> tuple:
        """Create training data from query examples."""
        X = []
        y = []
        
        for query_data in training_queries:
            query = query_data['query']
            results = query_data['results']
            relevance = query_data['relevance']  # List of relevance scores
            
            features = self.extract_features(query, results)
            X.extend(features)
            y.extend(relevance)
        
        return np.array(X), np.array(y)
    
    def train(self, training_queries: List[Dict[str, Any]]):
        """Train the learned reranker."""
        if self.model is None or self.scaler is None:
            logger.error("Scikit-learn not available. Cannot train model.")
            return
            
        X, y = self.create_training_data(training_queries)
        
        if len(X) == 0:
            logger.warning("No training data available")
            return
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        logger.info(f"Trained LearnedReranker on {len(X)} examples")
    
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rerank results using learned model."""
        if not self.is_trained or not results or self.model is None or self.scaler is None:
            return results
        
        # Extract features
        features = self.extract_features(query, results)
        
        if len(features) == 0:
            return results
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Predict relevance scores
        relevance_scores = self.model.predict_proba(features_scaled)[:, 1]
        
        # Add scores to results
        reranked_results = []
        for i, result in enumerate(results):
            result = result.copy()
            result['learned_score'] = float(relevance_scores[i])
            reranked_results.append(result)
        
        # Sort by learned score
        reranked_results.sort(key=lambda x: x['learned_score'], reverse=True)
        
        logger.info(f"Reranked {len(reranked_results)} results using learned model")
        return reranked_results

class AnswerGenerator:
    def __init__(self, confidence_threshold: float = 0.3):
        self.confidence_threshold = confidence_threshold
        logger.info(f"Initialized AnswerGenerator with threshold={confidence_threshold}")
    
    def generate_answer(self, query: str, contexts: List[Dict[str, Any]], 
                       mode: str = "hybrid") -> Dict[str, Any]:
        """Generate an answer from retrieved contexts."""
        if not contexts:
            return {
                'answer': None,
                'reasoning': 'No relevant contexts found',
                'confidence': 0.0,
                'citations': []
            }
        
        # Get the top context based on the mode
        top_context = contexts[0]
        
        # Determine confidence based on score
        if mode == "hybrid":
            confidence = top_context.get('hybrid_score', 0.0)
        elif mode == "learned":
            confidence = top_context.get('learned_score', 0.0)
        else:  # baseline
            confidence = top_context.get('vector_score', 0.0)
        
        # Check if confidence meets threshold
        if confidence < self.confidence_threshold:
            return {
                'answer': None,
                'reasoning': f'Confidence score {confidence:.3f} below threshold {self.confidence_threshold}',
                'confidence': confidence,
                'citations': []
            }
        
        # Extract answer from the best context
        answer_text = self.extract_answer(query, top_context)
        
        # Prepare citations
        citations = []
        for i, ctx in enumerate(contexts[:3]):  # Top 3 contexts
            citations.append({
                'text': ctx.get('content', '')[:200] + '...',
                'source': ctx.get('title', ctx.get('filename', 'Unknown')),
                'url': ctx.get('url', ''),
                'rank': i + 1,
                'score': ctx.get(f'{mode}_score', ctx.get('vector_score', 0.0))
            })
        
        return {
            'answer': answer_text,
            'reasoning': f'Generated from top context with confidence {confidence:.3f}',
            'confidence': confidence,
            'citations': citations
        }
    
    def extract_answer(self, query: str, context: Dict[str, Any]) -> str:
        """Extract a relevant answer from context."""
        content = context.get('content', '')
        
        # For this implementation, we'll return the first few sentences
        # that seem most relevant (containing query terms)
        sentences = re.split(r'[.!?]+', content)
        
        query_words = set(re.findall(r'\w+', query.lower()))
        
        # Score sentences by query term overlap
        scored_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:  # Skip very short sentences
                continue
            
            sentence_words = set(re.findall(r'\w+', sentence.lower()))
            overlap = len(query_words & sentence_words)
            scored_sentences.append((overlap, sentence))
        
        # Sort by relevance and take top sentences
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        
        # Combine top sentences up to a reasonable length
        answer_parts = []
        total_length = 0
        max_length = 300
        
        for score, sentence in scored_sentences:
            if score > 0 and total_length + len(sentence) <= max_length:
                answer_parts.append(sentence)
                total_length += len(sentence)
            
            if len(answer_parts) >= 3:  # Max 3 sentences
                break
        
        if answer_parts:
            return '. '.join(answer_parts) + '.'
        else:
            # Fallback to first part of content
            return content[:200] + '...' if len(content) > 200 else content
