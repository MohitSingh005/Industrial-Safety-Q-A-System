try:
    from flask import Flask, request, jsonify
    FLASK_AVAILABLE = True
except ImportError:
    Flask = None
    request = None
    jsonify = None
    FLASK_AVAILABLE = False
    print("Warning: Flask not available. API server will be disabled.")

import logging
import os
from search import SearchEngine
from config import API_HOST, API_PORT, CONFIDENCE_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if FLASK_AVAILABLE:
    app = Flask(__name__)
    
    # Initialize search engine
    search_engine = SearchEngine(confidence_threshold=CONFIDENCE_THRESHOLD)

    @app.route('/ask', methods=['POST'])
    def ask_question():
        """API endpoint for asking questions."""
        try:
            data = request.get_json()
            
            if not data or 'q' not in data:
                return jsonify({'error': 'Missing query parameter "q"'}), 400
            
            query = data['q']
            k = data.get('k', 10)
            mode = data.get('mode', 'hybrid')
            
            # Validate parameters
            if not isinstance(k, int) or k <= 0 or k > 50:
                return jsonify({'error': 'Parameter "k" must be an integer between 1 and 50'}), 400
            
            if mode not in ['baseline', 'hybrid', 'learned']:
                return jsonify({'error': 'Parameter "mode" must be one of: baseline, hybrid, learned'}), 400
            
            # Process question
            result = search_engine.ask(query, k, mode)
            
            # Format response
            response = {
                'answer': result['answer'],
                'reasoning': result['reasoning'],
                'confidence': result['confidence'],
                'reranker_used': result['reranker_used'],
                'citations': result['citations'],
                'contexts': []
            }
            
            # Add context information
            for ctx in result['contexts']:
                response['contexts'].append({
                    'content': ctx.get('content', '')[:300] + '...',
                    'source': ctx.get('title', ctx.get('filename', 'Unknown')),
                    'url': ctx.get('url', ''),
                    'score': ctx.get(f"{mode}_score", ctx.get('vector_score', 0.0))
                })
            
            return jsonify(response)
        
        except Exception as e:
            logger.error(f"Error processing request: {str(e)}")
            return jsonify({'error': 'Internal server error'}), 500

    @app.route('/stats', methods=['GET'])
    def get_stats():
        """Get search engine statistics."""
        try:
            stats = search_engine.get_stats()
            return jsonify(stats)
        
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            return jsonify({'error': 'Internal server error'}), 500

    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint."""
        return jsonify({'status': 'healthy', 'service': 'document-qa'})

    def start_api_server():
        """Start the API server."""
        logger.info(f"Starting API server on {API_HOST}:{API_PORT}")
        app.run(host=API_HOST, port=API_PORT, debug=False)

else:
    app = None
    search_engine = None
    
    def start_api_server():
        """Cannot start API server without Flask."""
        logger.error("Cannot start API server - Flask not available")

if __name__ == '__main__':
    if FLASK_AVAILABLE and app is not None:
        start_api_server()
    else:
        logger.error("Cannot start API server - Flask not available")