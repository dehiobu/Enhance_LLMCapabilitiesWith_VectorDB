"""
Embedding Generation Script
============================
This script generates vector embeddings from book text using SageMaker and HuggingFace models.
Embeddings are numerical representations that capture semantic meaning.
"""

import boto3
import json
import pandas as pd
import numpy as np
from typing import List, Dict
import logging
from botocore.exceptions import ClientError
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates vector embeddings using SageMaker HuggingFace models.
    Converts text descriptions into numerical vectors for semantic search.
    """
    
    def __init__(self, region_name='us-east-1'):
        """
        Initialize the embedding generator with AWS clients.
        
        Args:
            region_name (str): AWS region for SageMaker
        """
        self.region_name = region_name
        self.sagemaker_client = boto3.client('sagemaker', region_name=region_name)
        self.runtime_client = boto3.client('sagemaker-runtime', region_name=region_name)
        self.s3_client = boto3.client('s3', region_name=region_name)
        
        # Model configuration
        self.model_id = "sentence-transformers/all-MiniLM-L6-v2"  # Default embedding model
        self.endpoint_name = None
        self.embedding_dimension = 384  # Dimension for MiniLM model
        
        logger.info(f"Initialized EmbeddingGenerator in region: {region_name}")
    
    def deploy_embedding_model(self, 
                              endpoint_name=None,
                              instance_type='ml.m5.xlarge',
                              instance_count=1):
        """
        Deploy HuggingFace embedding model to SageMaker endpoint.
        This creates a real-time inference endpoint for generating embeddings.
        
        Args:
            endpoint_name (str): Name for the SageMaker endpoint
            instance_type (str): EC2 instance type for hosting
            instance_count (int): Number of instances for the endpoint
            
        Returns:
            str: Endpoint name
        """
        from sagemaker.huggingface import HuggingFaceModel
        import sagemaker
        
        if endpoint_name is None:
            endpoint_name = f"embedding-model-{int(time.time())}"
        
        self.endpoint_name = endpoint_name
        
        logger.info(f"Deploying embedding model to endpoint: {endpoint_name}")
        logger.info(f"Instance type: {instance_type}, Count: {instance_count}")
        
        try:
            # Get SageMaker session and role
            sess = sagemaker.Session()
            role = sagemaker.get_execution_role()
            
            # Create HuggingFace model configuration
            # This specifies which pre-trained model to use
            hub_config = {
                'HF_MODEL_ID': self.model_id,  # Model from HuggingFace Hub
                'HF_TASK': 'feature-extraction'  # Task type: convert text to vectors
            }
            
            # Create the HuggingFace model object
            huggingface_model = HuggingFaceModel(
                transformers_version='4.26',  # Transformers library version
                pytorch_version='1.13',        # PyTorch version
                py_version='py39',             # Python version
                env=hub_config,
                role=role
            )
            
            # Deploy the model to a SageMaker endpoint
            # This makes the model available for real-time inference
            predictor = huggingface_model.deploy(
                initial_instance_count=instance_count,
                instance_type=instance_type,
                endpoint_name=endpoint_name
            )
            
            logger.info(f"Model deployed successfully to endpoint: {endpoint_name}")
            return endpoint_name
            
        except Exception as e:
            logger.error(f"Error deploying model: {str(e)}")
            raise
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for a single text string.
        Converts text into a numerical vector representation.
        
        Args:
            text (str): Text to embed (e.g., book description)
            
        Returns:
            List[float]: Embedding vector (e.g., [0.23, -0.45, 0.87, ...])
        """
        if not self.endpoint_name:
            raise ValueError("No endpoint deployed. Call deploy_embedding_model() first.")
        
        try:
            # Prepare input data in JSON format
            payload = {
                "inputs": text
            }
            
            # Call SageMaker endpoint for inference
            response = self.runtime_client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType='application/json',
                Body=json.dumps(payload)
            )
            
            # Parse the response to get embedding vector
            result = json.loads(response['Body'].read().decode())
            
            # Result is typically a list of embeddings (one per input)
            # We take the first one since we're processing single texts
            embedding = result[0] if isinstance(result, list) else result
            
            return embedding
            
        except ClientError as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_batch_embeddings(self, 
                                 texts: List[str], 
                                 batch_size: int = 32,
                                 show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for multiple texts in batches.
        Processes large datasets efficiently by batching requests.
        
        Args:
            texts (List[str]): List of texts to embed
            batch_size (int): Number of texts to process at once
            show_progress (bool): Whether to show progress logs
            
        Returns:
            np.ndarray: Array of embeddings, shape (n_texts, embedding_dim)
        """
        logger.info(f"Generating embeddings for {len(texts)} texts in batches of {batch_size}")
        
        embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        # Process texts in batches to avoid overwhelming the endpoint
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            
            if show_progress:
                logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            # Generate embedding for each text in the batch
            for text in batch:
                try:
                    embedding = self.generate_embedding(text)
                    embeddings.append(embedding)
                except Exception as e:
                    logger.error(f"Error processing text (will use zero vector): {str(e)}")
                    # Use zero vector as fallback for failed embeddings
                    embeddings.append([0.0] * self.embedding_dimension)
            
            # Small delay to avoid throttling
            time.sleep(0.1)
        
        # Convert to numpy array for easier manipulation
        embeddings_array = np.array(embeddings)
        logger.info(f"Generated embeddings shape: {embeddings_array.shape}")
        
        return embeddings_array
    
    def embed_dataframe(self, 
                       df: pd.DataFrame, 
                       text_column: str = 'search_text',
                       id_column: str = 'book_id') -> pd.DataFrame:
        """
        Add embeddings to a pandas DataFrame of books.
        Creates a new column with vector embeddings for each book.
        
        Args:
            df (pd.DataFrame): DataFrame with book data
            text_column (str): Column containing text to embed
            id_column (str): Column with unique book IDs
            
        Returns:
            pd.DataFrame: DataFrame with added 'embedding' column
        """
        logger.info(f"Embedding DataFrame with {len(df)} rows")
        
        # Ensure we have a unique ID column
        if id_column not in df.columns:
            df[id_column] = range(len(df))
            logger.info(f"Created {id_column} column with sequential IDs")
        
        # Get all texts to embed
        texts = df[text_column].tolist()
        
        # Generate embeddings
        embeddings = self.generate_batch_embeddings(texts)
        
        # Add embeddings to DataFrame
        # Store as list for each row
        df['embedding'] = embeddings.tolist()
        
        logger.info("Successfully added embeddings to DataFrame")
        return df
    
    def save_embeddings(self, 
                       df: pd.DataFrame, 
                       output_path: str,
                       include_vectors: bool = True):
        """
        Save DataFrame with embeddings to file.
        Can save as CSV (without vectors) or pickle (with vectors).
        
        Args:
            df (pd.DataFrame): DataFrame with embeddings
            output_path (str): Path to save file
            include_vectors (bool): Whether to include embedding vectors
        """
        try:
            if include_vectors:
                # Save as pickle to preserve vector arrays
                df.to_pickle(output_path)
                logger.info(f"Saved embeddings with vectors to: {output_path}")
            else:
                # Save as CSV without embedding column (too large)
                df_no_vectors = df.drop('embedding', axis=1, errors='ignore')
                df_no_vectors.to_csv(output_path, index=False)
                logger.info(f"Saved data without vectors to: {output_path}")
                
        except Exception as e:
            logger.error(f"Error saving embeddings: {str(e)}")
            raise
    
    def cleanup_endpoint(self):
        """
        Delete the SageMaker endpoint to stop charges.
        Important: Always call this when done to avoid ongoing costs!
        """
        if not self.endpoint_name:
            logger.warning("No endpoint to cleanup")
            return
        
        try:
            logger.info(f"Deleting endpoint: {self.endpoint_name}")
            self.sagemaker_client.delete_endpoint(EndpointName=self.endpoint_name)
            logger.info("Endpoint deleted successfully")
            
            # Also delete the endpoint configuration
            self.sagemaker_client.delete_endpoint_config(
                EndpointConfigName=self.endpoint_name
            )
            logger.info("Endpoint configuration deleted")
            
        except Exception as e:
            logger.error(f"Error deleting endpoint: {str(e)}")
            raise
    
    def get_embedding_stats(self, embeddings: np.ndarray) -> Dict:
        """
        Calculate statistics about the generated embeddings.
        Useful for quality checking and debugging.
        
        Args:
            embeddings (np.ndarray): Array of embedding vectors
            
        Returns:
            Dict: Statistics about the embeddings
        """
        stats = {
            'count': len(embeddings),
            'dimension': embeddings.shape[1],
            'mean_magnitude': np.mean(np.linalg.norm(embeddings, axis=1)),
            'std_magnitude': np.std(np.linalg.norm(embeddings, axis=1)),
            'mean_value': np.mean(embeddings),
            'std_value': np.std(embeddings)
        }
        
        logger.info("=" * 50)
        logger.info("EMBEDDING STATISTICS")
        logger.info("=" * 50)
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        logger.info("=" * 50)
        
        return stats


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    """
    Main execution block for testing embedding generation.
    """
    
    # Initialize generator
    generator = EmbeddingGenerator(region_name='us-east-1')
    
    # Example: Deploy model (comment out if already deployed)
    # endpoint_name = generator.deploy_embedding_model(
    #     endpoint_name="library-embedding-endpoint",
    #     instance_type='ml.m5.xlarge'
    # )
    
    # Set existing endpoint name if already deployed
    generator.endpoint_name = "library-embedding-endpoint"
    
    # Load cleaned book data
    df = pd.read_csv('data/processed/library_books_clean.csv')
    logger.info(f"Loaded {len(df)} books for embedding")
    
    # Generate embeddings
    df_with_embeddings = generator.embed_dataframe(df, text_column='search_text')
    
    # Get statistics
    embeddings_array = np.array(df_with_embeddings['embedding'].tolist())
    generator.get_embedding_stats(embeddings_array)
    
    # Save results
    generator.save_embeddings(
        df_with_embeddings,
        'data/processed/library_books_with_embeddings.pkl',
        include_vectors=True
    )
    
    # Cleanup (uncomment to delete endpoint when done)
    # generator.cleanup_endpoint()
    
    logger.info("Embedding generation complete!")
