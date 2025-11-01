"""
Data Preparation Script for Library Book Dataset
=================================================
This script cleans and prepares the raw book data for embedding generation.
It handles missing values, formats dates, and creates structured text for semantic search.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Configure logging for tracking data preparation steps
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BookDataPreparation:
    """
    Handles cleaning and preparation of library book data.
    Converts raw CSV data into clean, structured format suitable for embeddings.
    """
    
    def __init__(self, input_file_path):
        """
        Initialize data preparation with input file path.
        
        Args:
            input_file_path (str): Path to raw book data CSV file
        """
        self.input_file_path = input_file_path
        self.df = None
        logger.info(f"Initialized BookDataPreparation with file: {input_file_path}")
    
    def load_data(self):
        """
        Load raw book data from CSV file.
        
        Returns:
            pandas.DataFrame: Loaded book data
        """
        try:
            self.df = pd.read_csv(self.input_file_path)
            logger.info(f"Successfully loaded {len(self.df)} records from {self.input_file_path}")
            logger.info(f"Columns found: {list(self.df.columns)}")
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def clean_publication_dates(self):
        """
        Clean and standardize publication date column.
        Handles various date formats and missing values.
        """
        if 'publication_date' not in self.df.columns:
            logger.warning("No 'publication_date' column found")
            return
        
        logger.info("Cleaning publication dates...")
        
        # Convert to datetime, handling errors
        self.df['pub_date'] = pd.to_datetime(
            self.df['publication_date'], 
            errors='coerce'  # Invalid dates become NaT (Not a Time)
        )
        
        # Fill missing dates with a default value
        default_date = pd.Timestamp('2000-01-01')
        self.df['pub_date'].fillna(default_date, inplace=True)
        
        # Extract year for easier filtering
        self.df['pub_year'] = self.df['pub_date'].dt.year
        
        logger.info(f"Date cleaning complete. Date range: {self.df['pub_year'].min()} to {self.df['pub_year'].max()}")
    
    def handle_missing_values(self):
        """
        Handle missing values in critical columns.
        Strategy: Fill with meaningful defaults or 'Unknown'
        """
        logger.info("Handling missing values...")
        
        # Define fill strategies for each column type
        text_columns = ['title', 'author', 'genre', 'description']
        numeric_columns = ['rating', 'pages']
        
        # Fill text columns with 'Unknown'
        for col in text_columns:
            if col in self.df.columns:
                self.df[col].fillna('Unknown', inplace=True)
        
        # Fill numeric columns with median values
        for col in numeric_columns:
            if col in self.df.columns:
                median_value = self.df[col].median()
                self.df[col].fillna(median_value, inplace=True)
                logger.info(f"Filled {col} missing values with median: {median_value}")
    
    def create_search_text(self):
        """
        Create a comprehensive search text field for semantic search.
        Combines multiple fields into a single rich text description.
        This is what will be converted to embeddings.
        """
        logger.info("Creating search text for embeddings...")
        
        def build_search_text(row):
            """
            Build a natural language description of each book.
            This helps the LLM understand context and meaning.
            """
            parts = []
            
            # Title and author (most important)
            if pd.notna(row.get('title')):
                parts.append(f"Title: {row['title']}")
            if pd.notna(row.get('author')):
                parts.append(f"Author: {row['author']}")
            
            # Genre and description
            if pd.notna(row.get('genre')):
                parts.append(f"Genre: {row['genre']}")
            if pd.notna(row.get('description')):
                parts.append(f"Description: {row['description']}")
            
            # Additional metadata
            if pd.notna(row.get('pub_year')):
                parts.append(f"Published: {int(row['pub_year'])}")
            if pd.notna(row.get('rating')):
                parts.append(f"Rating: {row['rating']}/5")
            if pd.notna(row.get('pages')):
                parts.append(f"Pages: {int(row['pages'])}")
            
            # Join all parts with line breaks for readability
            return " | ".join(parts)
        
        # Apply the function to create search text for each book
        self.df['search_text'] = self.df.apply(build_search_text, axis=1)
        logger.info("Search text creation complete")
        
        # Log a sample
        logger.info(f"Sample search text: {self.df['search_text'].iloc[0][:200]}...")
    
    def add_metadata_columns(self):
        """
        Add additional metadata columns for filtering and categorization.
        """
        logger.info("Adding metadata columns...")
        
        # Create reading level based on page count
        if 'pages' in self.df.columns:
            self.df['reading_level'] = pd.cut(
                self.df['pages'],
                bins=[0, 100, 300, 500, float('inf')],
                labels=['Quick Read', 'Medium Read', 'Long Read', 'Epic Read']
            )
        
        # Categorize by publication era
        if 'pub_year' in self.df.columns:
            self.df['era'] = pd.cut(
                self.df['pub_year'],
                bins=[0, 1950, 1990, 2010, float('inf')],
                labels=['Classic', 'Modern Classic', 'Contemporary', 'Recent']
            )
        
        logger.info("Metadata columns added successfully")
    
    def remove_duplicates(self):
        """
        Remove duplicate book entries based on title and author.
        """
        initial_count = len(self.df)
        
        # Consider books duplicate if they have same title and author
        if 'title' in self.df.columns and 'author' in self.df.columns:
            self.df.drop_duplicates(subset=['title', 'author'], keep='first', inplace=True)
            
        removed_count = initial_count - len(self.df)
        logger.info(f"Removed {removed_count} duplicate entries")
    
    def save_cleaned_data(self, output_path):
        """
        Save the cleaned and prepared data to CSV.
        
        Args:
            output_path (str): Path to save cleaned data
        """
        try:
            self.df.to_csv(output_path, index=False)
            logger.info(f"Cleaned data saved to: {output_path}")
            logger.info(f"Final dataset size: {len(self.df)} books")
            logger.info(f"Final columns: {list(self.df.columns)}")
        except Exception as e:
            logger.error(f"Error saving cleaned data: {str(e)}")
            raise
    
    def get_data_summary(self):
        """
        Generate and log a summary of the cleaned dataset.
        
        Returns:
            dict: Summary statistics
        """
        summary = {
            'total_books': len(self.df),
            'columns': list(self.df.columns),
            'date_range': f"{self.df['pub_year'].min()} - {self.df['pub_year'].max()}",
            'unique_authors': self.df['author'].nunique() if 'author' in self.df.columns else 0,
            'unique_genres': self.df['genre'].nunique() if 'genre' in self.df.columns else 0,
        }
        
        logger.info("=" * 50)
        logger.info("DATA SUMMARY")
        logger.info("=" * 50)
        for key, value in summary.items():
            logger.info(f"{key}: {value}")
        logger.info("=" * 50)
        
        return summary
    
    def run_full_pipeline(self, output_path):
        """
        Execute the complete data preparation pipeline.
        
        Args:
            output_path (str): Path to save cleaned data
            
        Returns:
            pandas.DataFrame: Cleaned and prepared data
        """
        logger.info("Starting full data preparation pipeline...")
        
        # Step 1: Load data
        self.load_data()
        
        # Step 2: Clean dates
        self.clean_publication_dates()
        
        # Step 3: Handle missing values
        self.handle_missing_values()
        
        # Step 4: Remove duplicates
        self.remove_duplicates()
        
        # Step 5: Add metadata
        self.add_metadata_columns()
        
        # Step 6: Create search text
        self.create_search_text()
        
        # Step 7: Save cleaned data
        self.save_cleaned_data(output_path)
        
        # Step 8: Generate summary
        self.get_data_summary()
        
        logger.info("Data preparation pipeline completed successfully!")
        return self.df


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    """
    Main execution block for testing the data preparation script.
    """
    
    # Example usage
    input_file = "data/raw/library_books_raw.csv"
    output_file = "data/processed/library_books_clean.csv"
    
    # Initialize and run pipeline
    prep = BookDataPreparation(input_file)
    cleaned_data = prep.run_full_pipeline(output_file)
    
    # Display sample of cleaned data
    print("\n" + "=" * 50)
    print("SAMPLE OF CLEANED DATA")
    print("=" * 50)
    print(cleaned_data[['title', 'author', 'genre', 'search_text']].head(3))
