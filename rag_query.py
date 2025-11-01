"""
RAG Query System - Retrieval Augmented Generation
==================================================
This script implements the complete RAG pipeline:
1. User asks a question about books
2. Query is embedded to vector
3. Semantic search retrieves relevant books
4. LLM generates natural language recommendation
"""

import boto3
import json
from typing import List, Dict
import logging
from opensearch_indexing import OpenSearchVectorDB
from embedding_generation import EmbeddingGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGQuerySystem:
    """
    Complete RAG system for library book recommendations.
    Combines semantic search with large language model generation.
    """
    
    def __init__(self,
                 opensearch_endpoint: str,
                 embedding_endpoint: str,
                 llm_endpoint: str,
                 region: str = 'us-east-1'):
        """
        Initialize RAG system with all required endpoints.
        
        Args:
            opensearch_endpoint (str): OpenSearch domain endpoint
            embedding_endpoint (str): SageMaker embedding model endpoint
            llm_endpoint (str): SageMaker LLM endpoint
            region (str): AWS region
        """
        self.region = region
        
        # Initialize vector database client
        self.vector_db = OpenSearchVectorDB(
            domain_endpoint=opensearch_endpoint,
            region=region
        )
        logger.info("OpenSearch client initialized")
        
        # Initialize embedding generator
        self.embedding_gen = EmbeddingGenerator(region_name=region)
        self.embedding_gen.endpoint_name = embedding_endpoint
        logger.info(f"Embedding endpoint set: {embedding_endpoint}")
        
        # Initialize SageMaker runtime for LLM
        self.llm_endpoint = llm_endpoint
        self.runtime_client = boto3.client('sagemaker-runtime', region_name=region)
        logger.info(f"LLM endpoint set: {llm_endpoint}")
        
        logger.info("RAG Query System initialized successfully")
    
    def embed_query(self, query: str) -> List[float]:
        """
        Convert user query text to embedding vector.
        
        Args:
            query (str): User's question (e.g., "I want exciting adventure books")
            
        Returns:
            List[float]: Query embedding vector
        """
        logger.info(f"Embedding query: {query}")
        embedding = self.embedding_gen.generate_embedding(query)
        return embedding
    
    def retrieve_relevant_books(self,
                                query_vector: List[float],
                                k: int = 5,
                                filters: Dict = None) -> List[Dict]:
        """
        Retrieve books similar to the query using semantic search.
        This is the "Retrieval" part of RAG.
        
        Args:
            query_vector (List[float]): Query embedding
            k (int): Number of books to retrieve
            filters (Dict): Optional filters (genre, year, etc.)
            
        Returns:
            List[Dict]: Retrieved books with metadata
        """
        logger.info(f"Retrieving top {k} relevant books")
        results = self.vector_db.vector_search(
            query_vector=query_vector,
            k=k,
            filters=filters
        )
        return results
    
    def format_context_for_llm(self, books: List[Dict], query: str) -> str:
        """
        Format retrieved books into context for the LLM.
        Creates a structured prompt with book information.
        
        Args:
            books (List[Dict]): Retrieved books
            query (str): Original user query
            
        Returns:
            str: Formatted context string
        """
        # Build context with book information
        context_parts = [
            "You are a helpful librarian assistant. A patron has asked for book recommendations.",
            f"\nPatron's request: {query}",
            "\nHere are the most relevant books from our library:\n"
        ]
        
        # Add each book's information
        for i, book in enumerate(books, 1):
            book_info = [
                f"\n{i}. {book.get('title', 'Unknown Title')}",
                f"   Author: {book.get('author', 'Unknown')}",
                f"   Genre: {book.get('genre', 'Unknown')}",
            ]
            
            # Add description if available
            if book.get('description'):
                book_info.append(f"   Description: {book['description'][:200]}...")
            
            # Add publication year and rating
            if book.get('pub_year'):
                book_info.append(f"   Published: {book['pub_year']}")
            if book.get('rating'):
                book_info.append(f"   Rating: {book['rating']}/5")
            
            context_parts.extend(book_info)
        
        # Add instruction for response
        context_parts.extend([
            "\n\nBased on these books, provide a warm, conversational recommendation.",
            "Explain why these books match the patron's interests.",
            "Keep your response concise (3-4 sentences)."
        ])
        
        return "\n".join(context_parts)
    
    def generate_llm_response(self, prompt: str, max_tokens: int = 200) -> str:
        """
        Generate natural language response using LLM.
        This is the "Generation" part of RAG.
        
        Args:
            prompt (str): Context and instruction for LLM
            max_tokens (int): Maximum length of response
            
        Returns:
            str: Generated recommendation text
        """
        logger.info("Generating LLM response")
        
        # Prepare input for LLM
        # Format depends on the specific model (e.g., Falcon, Llama)
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": 0.7,  # Creativity level (0=deterministic, 1=creative)
                "top_p": 0.9,        # Nucleus sampling parameter
                "do_sample": True    # Enable sampling for varied responses
            }
        }
        
        try:
            # Call SageMaker endpoint
            response = self.runtime_client.invoke_endpoint(
                EndpointName=self.llm_endpoint,
                ContentType='application/json',
                Body=json.dumps(payload)
            )
            
            # Parse response
            result = json.loads(response['Body'].read().decode())
            
            # Extract generated text (format varies by model)
            if isinstance(result, list) and len(result) > 0:
                generated_text = result[0].get('generated_text', '')
            elif isinstance(result, dict):
                generated_text = result.get('generated_text', result.get('outputs', ''))
            else:
                generated_text = str(result)
            
            # Clean up the response
            # Remove the original prompt if it's echoed back
            if prompt in generated_text:
                generated_text = generated_text.replace(prompt, '').strip()
            
            logger.info("LLM response generated successfully")
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating LLM response: {str(e)}")
            # Fallback to simple template-based response
            return self._generate_fallback_response(prompt)
    
    def _generate_fallback_response(self, context: str) -> str:
        """
        Generate simple template-based response if LLM fails.
        
        Args:
            context (str): Context with book information
            
        Returns:
            str: Simple recommendation text
        """
        return ("Based on your interests, I found several great books in our collection. "
                "These titles should match what you're looking for. "
                "Feel free to ask for more specific recommendations!")
    
    def query(self,
              user_query: str,
              num_books: int = 5,
              filters: Dict = None,
              return_books: bool = False) -> Dict:
        """
        Complete RAG pipeline - main entry point.
        
        Process:
        1. Embed user query
        2. Retrieve relevant books
        3. Format context
        4. Generate LLM response
        
        Args:
            user_query (str): User's question about books
            num_books (int): Number of books to retrieve
            filters (Dict): Optional filters
            return_books (bool): Whether to include retrieved books in response
            
        Returns:
            Dict: Response with recommendation and optional book details
        """
        logger.info("=" * 60)
        logger.info("STARTING RAG QUERY PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Query: {user_query}")
        
        # Step 1: Embed the query
        logger.info("\n[Step 1] Embedding query...")
        query_vector = self.embed_query(user_query)
        
        # Step 2: Retrieve relevant books
        logger.info("\n[Step 2] Retrieving relevant books from vector database...")
        retrieved_books = self.retrieve_relevant_books(
            query_vector=query_vector,
            k=num_books,
            filters=filters
        )
        
        if not retrieved_books:
            logger.warning("No books retrieved")
            return {
                'recommendation': "I couldn't find any books matching your request. Could you try rephrasing?",
                'books': []
            }
        
        # Step 3: Format context for LLM
        logger.info("\n[Step 3] Formatting context for LLM...")
        context = self.format_context_for_llm(retrieved_books, user_query)
        
        # Step 4: Generate natural language response
        logger.info("\n[Step 4] Generating LLM response...")
        recommendation = self.generate_llm_response(context)
        
        # Prepare final response
        response = {
            'recommendation': recommendation,
            'query': user_query,
            'num_books_retrieved': len(retrieved_books)
        }
        
        # Optionally include book details
        if return_books:
            response['books'] = [
                {
                    'title': book.get('title'),
                    'author': book.get('author'),
                    'genre': book.get('genre'),
                    'rating': book.get('rating'),
                    'similarity_score': book.get('similarity_score')
                }
                for book in retrieved_books
            ]
        
        logger.info("\n" + "=" * 60)
        logger.info("RAG QUERY COMPLETED")
        logger.info("=" * 60)
        
        return response
    
    def interactive_mode(self):
        """
        Run interactive command-line interface for testing.
        Allows continuous querying for book recommendations.
        """
        print("\n" + "=" * 60)
        print("Library Book Recommendation System - Interactive Mode")
        print("=" * 60)
        print("Ask me about books! (Type 'quit' to exit)")
        print("=" * 60 + "\n")
        
        while True:
            # Get user input
            user_query = input("\n📚 What kind of books are you looking for? ").strip()
            
            # Check for exit
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using the library system. Goodbye! 👋")
                break
            
            if not user_query:
                print("Please enter a valid query.")
                continue
            
            # Process query
            try:
                result = self.query(
                    user_query=user_query,
                    num_books=5,
                    return_books=True
                )
                
                # Display recommendation
                print("\n" + "=" * 60)
                print("📖 RECOMMENDATION:")
                print("=" * 60)
                print(result['recommendation'])
                
                # Display retrieved books
                if result.get('books'):
                    print("\n" + "-" * 60)
                    print("Top matching books:")
                    print("-" * 60)
                    for i, book in enumerate(result['books'], 1):
                        print(f"{i}. {book['title']} by {book['author']}")
                        print(f"   Genre: {book['genre']} | Rating: {book['rating']}/5")
                        print(f"   Match Score: {book['similarity_score']:.3f}")
                
            except Exception as e:
                print(f"\n❌ Error processing query: {str(e)}")
                logger.error(f"Error in interactive mode: {str(e)}", exc_info=True)


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    """
    Main execution block for testing RAG system.
    """
    
    # Configuration - Replace with your actual endpoints
    OPENSEARCH_ENDPOINT = "search-library-vector-db-xxxxx.us-east-1.es.amazonaws.com"
    EMBEDDING_ENDPOINT = "embedding-model-endpoint"
    LLM_ENDPOINT = "llm-falcon-7b-endpoint"
    REGION = "us-east-1"
    
    # Initialize RAG system
    rag_system = RAGQuerySystem(
        opensearch_endpoint=OPENSEARCH_ENDPOINT,
        embedding_endpoint=EMBEDDING_ENDPOINT,
        llm_endpoint=LLM_ENDPOINT,
        region=REGION
    )
    
    # Example queries
    test_queries = [
        "I want exciting adventure books with pirates",
        "Looking for mystery novels set in Victorian England",
        "What science fiction books do you have about space exploration?",
        "I need a quick read for a beach vacation"
    ]
    
    # Test each query
    for query in test_queries:
        print("\n" + "=" * 80)
        result = rag_system.query(
            user_query=query,
            num_books=5,
            return_books=True
        )
        
        print(f"\nQuery: {query}")
        print(f"\nRecommendation:\n{result['recommendation']}")
        print(f"\nBooks retrieved: {result['num_books_retrieved']}")
        
    # Uncomment to run interactive mode
    # rag_system.interactive_mode()
