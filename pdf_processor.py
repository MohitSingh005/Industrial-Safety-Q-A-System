import os
import json
import logging
from typing import List, Dict, Any
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None
    print("Warning: PyPDF2 not available. PDF processing will be disabled.")
from io import BytesIO
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFProcessor:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from a PDF file."""
        if PyPDF2 is None:
            logger.error("PyPDF2 not available. Cannot extract text from PDF.")
            return ""
        
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
            
            # Clean up the text
            text = self.clean_text(text)
            logger.info(f"Extracted text from {pdf_path}: {len(text)} characters")
            return text
        
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {str(e)}")
            return ""
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere with processing
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\'\/]', '', text)
        
        # Normalize line breaks
        text = text.replace('\n', ' ').replace('\r', ' ')
        
        return text.strip()
    
    def extract_text_from_txt(self, txt_path: str) -> str:
        """Extract text from a text file."""
        try:
            with open(txt_path, 'r', encoding='utf-8') as file:
                text = file.read()
            
            # Clean up the text
            text = self.clean_text(text)
            logger.info(f"Extracted text from {txt_path}: {len(text)} characters")
            return text
        
        except Exception as e:
            logger.error(f"Error reading text from {txt_path}: {str(e)}")
            return ""
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Find the end position for this chunk
            end = start + self.chunk_size
            
            # If we're not at the end of the text, try to break at a sentence or word boundary
            if end < len(text):
                # Look for sentence boundaries (., !, ?)
                sentence_end = text.rfind('.', start, end)
                if sentence_end == -1:
                    sentence_end = text.rfind('!', start, end)
                if sentence_end == -1:
                    sentence_end = text.rfind('?', start, end)
                
                # If no sentence boundary found, look for word boundary
                if sentence_end == -1:
                    word_end = text.rfind(' ', start, end)
                    if word_end != -1:
                        end = word_end
                else:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def load_sources(self, sources_path: str) -> Dict[str, Dict[str, str]]:
        """Load source metadata from JSON file."""
        try:
            with open(sources_path, 'r') as f:
                sources = json.load(f)
            logger.info(f"Loaded {len(sources)} source entries")
            return sources
        except Exception as e:
            logger.error(f"Error loading sources from {sources_path}: {str(e)}")
            return {}
    
    def process_pdfs(self, pdf_directory: str, sources_path: str) -> List[Dict[str, Any]]:
        """Process all PDFs and text files in directory and return structured data."""
        sources = self.load_sources(sources_path)
        processed_docs = []
        
        if not os.path.exists(pdf_directory):
            logger.error(f"Document directory not found: {pdf_directory}")
            return processed_docs
        
        # Look for both PDF and text files
        all_files = os.listdir(pdf_directory)
        pdf_files = [f for f in all_files if f.lower().endswith('.pdf')]
        txt_files = [f for f in all_files if f.lower().endswith('.txt')]
        
        logger.info(f"Found {len(pdf_files)} PDF files and {len(txt_files)} text files to process")
        
        # Process PDF files
        for pdf_file in pdf_files:
            pdf_path = os.path.join(pdf_directory, pdf_file)
            
            # Extract text from PDF
            text = self.extract_text_from_pdf(pdf_path)
            if not text:
                logger.warning(f"No text extracted from {pdf_file}")
                continue
            
            # Get metadata from sources
            source_info = sources.get(pdf_file, {})
            title = source_info.get('title', pdf_file.replace('.pdf', ''))
            url = source_info.get('url', '')
            
            # Chunk the text
            chunks = self.chunk_text(text)
            
            processed_docs.append({
                'filename': pdf_file,
                'title': title,
                'url': url,
                'content': text,
                'chunks': chunks
            })
            
            logger.info(f"Processed {pdf_file}: {len(chunks)} chunks")
        
        # Process text files
        for txt_file in txt_files:
            txt_path = os.path.join(pdf_directory, txt_file)
            
            # Read text from file
            text = self.extract_text_from_txt(txt_path)
            if not text:
                logger.warning(f"No text extracted from {txt_file}")
                continue
            
            # Get metadata from sources
            source_info = sources.get(txt_file, {})
            title = source_info.get('title', txt_file.replace('.txt', ''))
            url = source_info.get('url', '')
            
            # Chunk the text
            chunks = self.chunk_text(text)
            
            processed_docs.append({
                'filename': txt_file,
                'title': title,
                'url': url,
                'content': text,
                'chunks': chunks
            })
            
            logger.info(f"Processed {txt_file}: {len(chunks)} chunks")
        
        return processed_docs
