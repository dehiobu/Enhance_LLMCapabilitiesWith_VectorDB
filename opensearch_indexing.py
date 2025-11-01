"""
OpenSearch Vector Database Indexing
====================================
This script indexes book embeddings into Amazon OpenSearch Service.
Creates a vector database for fast semantic similarity search.
"""

from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth
import boto3
import pandas as pd
import numpy as np
import json
import logging
from typing import List, Dict
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OpenSearchVectorDB:
    """
    Manages vector database operations in Amazon OpenSearch Service.
    Handles index creation, document ingestion, and vector search.
    """
    
    def __init__(self, 
                 domain_endpoint: str,
                 region: str = 'us-east-1',
                 index_name: str = 'library_books'):
        """
        Initialize connection to OpenSearch domain.
        
        Args:
            domain_endpoint (str): OpenSearch domain endpoint (without https://)
            region (str): AWS region
            index_name (str): Name for the vector index
        """
        self.domain_endpoint = domain_endpoint
        self.region = region
        self.index_name = index_name
        
        # Create AWS authentication for OpenSearch
        credentials = boto3.Session().get_credentials()
        self.auth = AWSV4SignerAuth(credentials, region)
        
        # Create OpenSearch client with AWS authentication
        self.client = OpenSearch(
            hosts=[{'host': domain_endpoint, 'port': 443}],
            http_auth=self.auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30
        )
        
        logger.info(f"Connected to OpenSearch domain: {domain_endpoint}")
        logger.info(f"Index name: {index_name}")
    
    def create_index(self, embedding_dimension: int = 384, force_recreate: bool = False):
        """
        Create an OpenSearch index with vector field mappings.
        This defines the structure for storing book data and embeddings.
        
        Args:
            embedding_dimension (int): Dimension of embedding vectors
            force_recreate (bool): Delete existing index if it exists
        """
        # Check if index already exists
        if self.client.indices.exists(index=self.index_name):
            if force_recreate:
                logger.warning(f"Deleting existing index: {self.index_name}")
                self.client.indices.delete(index=self.index_name)
            else:
                logger.info(f"Index {self.index_name} already exists. Skipping creation.")
                return
        
        logger.info(f"Creating index: {self.index_name}")
        
        # Define index mappings and settings
        # This configures how documents are stored and searched
        index_body = {
            "settings": {
                "index": {
                    # k-NN plugin settings for vector search
                    "knn": True,  # Enable k-nearest neighbors search
                    "knn.algo_param.ef_search": 512,  # Search accuracy parameter
                    "number_of_shards": 1,
                    "number_of_replicas": 0
                }
            },
            "mappings": {
                "properties": {
                    # Book metadata fields
                    "book_id": {
                        "type": "keyword"  # Exact match field
                    },
                    "title": {
                        "type": "text",  # Full-text searchable
                        "fields": {
                            "keyword": {
                                "type": "keyword"  # Also support exact match
                            }
                        }
                    },
                    "author": {
                        "type": "text",
                        "fields": {
                            "keyword": {
                                "type": "keyword"
                            }
                        }
                    },
                    "genre": {
                        "type": "keyword"  # For filtering
                    },
                    "description": {
                        "type": "text"  # Full description text
                    },
                    "search_text": {
                        "type": "text"  # Combined search text
                    },
                    "pub_year": {
                        "type": "integer"  # For range filtering
                    },
                    "rating": {
                        "type": "float"  # Book rating
                    },
                    "pages": {
                        "type": "integer"
                    },
                    "reading_level": {
                        "type": "keyword"  # Quick/Medium/Long/Epic
                    },
                    "era": {
                        "type": "keyword"  # Classic/Modern/Contemporary/Recent
                    },
                    # VECTOR FIELD - Most important for semantic search
                    "embedding": {
                        "type": "knn_vector",  # Special vector field type
                        "dimension": embedding_dimension,  # Must match model output
                        "method": {
                            "name": "hnsw",  # Hierarchical Navigable Small World algorithm
                            "space_type": "cosinesimil",  # Cosine similarity for comparison
                            "engine": "nmslib",  # Vector search engine
                            "parameters": {
                                "ef_construction": 512,  # Index building parameter
                                "m": 16  # Number of connections per node
                            }
                        }
                    }
                }
            }
        }
        
        # Create the index with defined structure
        response = self.client.indices.create(
            index=self.index_name,
            body=index_body
        )
        
        logger.info(f"Index created successfully: {response}")
    
    def index_document(self, doc: Dict, doc_id: str = None):
        """
        Index a single document into OpenSearch.
        
        Args:
            doc (Dict): Document to index (book data with embedding)
            doc_id (str): Optional document ID (uses book_id if not provided)
        """
        if doc_id is None:
            doc_id = doc.get('book_id', str(time.time()))
        
        try:
            response = self.client.index(
                index=self.index_name,
                id=doc_id,
                body=doc,
                refresh=True  # Make document immediately searchable
            )
            return response
        except Exception as e:
            logger.error(f"Error indexing document {doc_id}: {str(e)}")
            raise
    
    def bulk_index_documents(self, 
                            documents: List[Dict], 
                            batch_size: int = 100,
                            show_progress: bool = True):
        """
        Index multiple documents in bulk for efficiency.
        Processes large datasets by batching requests.
        
        Args:
            documents (List[Dict]): List of documents to index
            batch_size (int): Number of documents per batch
            show_progress (bool): Show progress logging
        """
        logger.info(f"Bulk indexing {len(documents)} documents in batches of {batch_size}")
        
        total_batches = (len(documents) + batch_size - 1) // batch_size
        indexed_count = 0
        
        # Process in batches
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            
            if show_progress:
                logger.info(f"Indexing batch {batch_num}/{total_batches}")
            
            # Prepare bulk request body
            # Format: {action}\n{document}\n{action}\n{document}\n...
            bulk_body = []
            for doc in batch:
                # Action: specify index operation
                action = {
                    "index": {
                        "_index": self.index_name,
                        "_id": doc.get('book_id', str(time.time()))
                    }
                }
                bulk_body.append(json.dumps(action))
                bulk_body.append(json.dumps(doc))
            
            # Join with newlines as required by bulk API
            bulk_request = '\n'.join(bulk_body) + '\n'
            
            try:
                # Execute bulk request
                response = self.client.bulk(
                    body=bulk_request,
                    refresh=False  # Don't refresh after each batch
                )
                
                # Check for errors in response
                if response.get('errors'):
                    error_items = [item for item in response['items'] if 'error' in item.get('index', {})]
                    logger.error(f"Errors in batch {batch_num}: {len(error_items)} failures")
                    for error in error_items[:3]:  # Log first 3 errors
                        logger.error(f"Error: {error}")
                else:
                    indexed_count += len(batch)
                    
            except Exception as e:
                logger.error(f"Error in bulk indexing batch {batch_num}: {str(e)}")
        
        # Refresh index after all batches to make documents searchable
        self.client.indices.refresh(index=self.index_name)
        logger.info(f"Successfully indexed {indexed_count}/{len(documents)} documents")
    
    def index_from_dataframe(self, df: pd.DataFrame):
        """
        Index books from a pandas DataFrame.
        Converts DataFrame rows to documents and indexes them.
        
        Args:
            df (pd.DataFrame): DataFrame with book data and embeddings
        """
        logger.info(f"Preparing {len(df)} books from DataFrame for indexing")
        
        # Convert DataFrame to list of documents
        documents = []
        for idx, row in df.iterrows():
            doc = row.to_dict()
            
            # Convert numpy arrays to lists for JSON serialization
            if 'embedding' in doc and isinstance(doc['embedding'], np.ndarray):
                doc['embedding'] = doc['embedding'].tolist()
            elif 'embedding' in doc and isinstance(doc['embedding'], list):
                pass  # Already a list
            else:
                logger.warning(f"Row {idx} missing embedding, skipping")
                continue
            
            # Ensure book_id exists
            if 'book_id' not in doc:
                doc['book_id'] = str(idx)
            
            # Remove any NaN values that can't be JSON serialized
            doc = {k: v for k, v in doc.items() if pd.notna(v)}
            
            documents.append(doc)
        
        # Bulk index all documents
        self.bulk_index_documents(documents)
    
    def vector_search(self, 
                     query_vector: List[float], 
                     k: int = 10,
                     filters: Dict = None) -> List[Dict]:
        """
        Perform vector similarity search to find similar books.
        This is the core of semantic search!
        
        Args:
            query_vector (List[float]): Query embedding vector
            k (int): Number of results to return
            filters (Dict): Optional metadata filters (e.g., genre, year range)
            
        Returns:
            List[Dict]: List of matching books with similarity scores
        """
        logger.info(f"Performing vector search for top {k} results")
        
        # Build k-NN query for vector similarity
        query_body = {
            "size": k,  # Number of results
            "query": {
                "knn": {
                    "embedding": {  # Search in embedding field
                        "vector": query_vector,  # Query vector
                        "k": k  # k-nearest neighbors
                    }
                }
            },
            # Return these fields in results
            "_source": [
                "book_id", "title", "author", "genre", 
                "description", "pub_year", "rating", "search_text"
            ]
        }
        
        # Add filters if provided
        if filters:
            # Combine k-NN with boolean filters
            query_body["query"] = {
                "bool": {
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_vector,
                                    "k": k
                                }
                            }
                        }
                    ],
                    "filter": []
                }
            }
            
            # Add each filter condition
            for field, value in filters.items():
                query_body["query"]["bool"]["filter"].append({
                    "term": {field: value}
                })
        
        try:
            # Execute search
            response = self.client.search(
                index=self.index_name,
                body=query_body
            )
            
            # Parse results
            hits = response['hits']['hits']
            results = []
            
            for hit in hits:
                result = hit['_source']
                result['similarity_score'] = hit['_score']  # Similarity score
                results.append(result)
            
            logger.info(f"Found {len(results)} matching books")
            return results
            
        except Exception as e:
            logger.error(f"Error performing vector search: {str(e)}")
            raise
    
    def get_index_stats(self) -> Dict:
        """
        Get statistics about the index.
        
        Returns:
            Dict: Index statistics
        """
        try:
            stats = self.client.indices.stats(index=self.index_name)
            doc_count = stats['indices'][self.index_name]['total']['docs']['count']
            size_bytes = stats['indices'][self.index_name]['total']['store']['size_in_bytes']
            
            index_stats = {
                'document_count': doc_count,
                'size_mb': round(size_bytes / (1024 * 1024), 2),
                'index_name': self.index_name
            }
            
            logger.info("=" * 50)
            logger.info("INDEX STATISTICS")
            logger.info("=" * 50)
            for key, value in index_stats.items():
                logger.info(f"{key}: {value}")
            logger.info("=" * 50)
            
            return index_stats
            
        except Exception as e:
            logger.error(f"Error getting index stats: {str(e)}")
            return {}
    
    def delete_index(self):
        """
        Delete the index. Use with caution!
        """
        logger.warning(f"Deleting index: {self.index_name}")
        try:
            response = self.client.indices.delete(index=self.index_name)
            logger.info(f"Index deleted: {response}")
        except Exception as e:
            logger.error(f"Error deleting index: {str(e)}")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    """
    Main execution block for testing OpenSearch indexing.
    """
    
    # Configuration
    DOMAIN_ENDPOINT = "search-library-vector-db-xxxxx.us-east-1.es.amazonaws.com"  # Replace with your endpoint
    REGION = "us-east-1"
    INDEX_NAME = "library_books"
    EMBEDDING_DIM = 384
    
    # Initialize OpenSearch client
    vector_db = OpenSearchVectorDB(
        domain_endpoint=DOMAIN_ENDPOINT,
        region=REGION,
        index_name=INDEX_NAME
    )
    
    # Create index
    vector_db.create_index(
        embedding_dimension=EMBEDDING_DIM,
        force_recreate=False  # Set to True to recreate index
    )
    
    # Load book data with embeddings
    df = pd.read_pickle('data/processed/library_books_with_embeddings.pkl')
    logger.info(f"Loaded {len(df)} books with embeddings")
    
    # Index all books
    vector_db.index_from_dataframe(df)
    
    # Get index statistics
    stats = vector_db.get_index_stats()
    
    # Test search with first book's embedding
    test_vector = df['embedding'].iloc[0]
    results = vector_db.vector_search(test_vector, k=5)
    
    logger.info("\n" + "=" * 50)
    logger.info("TEST SEARCH RESULTS")
    logger.info("=" * 50)
    for i, result in enumerate(results, 1):
        logger.info(f"{i}. {result['title']} by {result['author']}")
        logger.info(f"   Score: {result['similarity_score']:.4f}")
    
    logger.info("\nOpenSearch indexing complete!")
