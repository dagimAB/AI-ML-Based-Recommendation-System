"""
Core Recommendation Engine - Content-Based Filtering
======================================================
This module implements the content-based recommendation engine using
TF-IDF vectorization and cosine similarity matching.

Author: ML Group
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict


class ContentBasedEngine:
    """
    Content-Based Filtering Engine for business recommendations.
    
    Uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
    to convert text data into numerical vectors, then computes cosine similarity
    to find textually similar businesses.
    """
    
    def __init__(self, max_features: int = 50, ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the Content-Based Engine.
        
        Args:
            max_features (int): Maximum number of features for TF-IDF. Default: 50
            ngram_range (Tuple[int, int]): N-gram range for TF-IDF. Default: (1, 2)
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=1,
            max_df=0.9,
            lowercase=True,
            stop_words="english"
        )
        
        self.tfidf_matrix = None
        self.similarity_matrix = None
        self.business_ids = None
        self.metadata = None
        self.is_fitted = False
        
    
    def fit(self, df: pd.DataFrame, metadata_column: str = "metadata") -> None:
        """
        Fit the TF-IDF vectorizer and compute similarity matrix.
        
        Args:
            df (pd.DataFrame): Business dataframe with metadata column
            metadata_column (str): Name of the text column to vectorize
            
        Raises:
            ValueError: If metadata_column not found in dataframe
        """
        if metadata_column not in df.columns:
            raise ValueError(f"Column '{metadata_column}' not found in dataframe")
        
        # Store metadata
        self.metadata = df[metadata_column].values
        self.business_ids = df["business_id"].values
        
        print(f"Fitting TF-IDF Vectorizer...")
        print(f"  - Number of documents: {len(df)}")
        print(f"  - Metadata column: {metadata_column}")
        
        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(self.metadata)
        
        print(f"✓ TF-IDF Matrix created")
        print(f"  - Matrix shape: {self.tfidf_matrix.shape}")
        print(f"  - Sparsity: {1 - (self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])):.2%}")
        
        # Compute cosine similarity matrix
        print(f"Computing Cosine Similarity Matrix...")
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        print(f"✓ Cosine Similarity Matrix computed")
        print(f"  - Matrix shape: {self.similarity_matrix.shape}")
        
        self.is_fitted = True
        
    
    def get_content_recommendations(
        self,
        business_id: int,
        top_n: int = 5,
        include_self: bool = False
    ) -> List[Tuple[int, float]]:
        """
        Get content-based recommendations for a specific business.
        
        Returns the most textually similar businesses based on their
        TF-IDF vectors and cosine similarity scores.
        
        Args:
            business_id (int): Target business ID
            top_n (int): Number of recommendations to return
            include_self (bool): Whether to include the query business itself
            
        Returns:
            List[Tuple[int, float]]: List of (business_id, similarity_score) tuples
            
        Raises:
            RuntimeError: If engine is not fitted
            ValueError: If business_id not found
        """
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        # Find index of business_id
        idx = np.where(self.business_ids == business_id)[0]
        if len(idx) == 0:
            raise ValueError(f"Business ID {business_id} not found in dataset")
        
        idx = idx[0]
        
        # Get similarity scores for all businesses
        similarity_scores = self.similarity_matrix[idx]
        
        # Sort in descending order
        sorted_indices = np.argsort(similarity_scores)[::-1]
        
        # Filter out self if not including it
        if not include_self:
            sorted_indices = sorted_indices[sorted_indices != idx]
        
        # Get top N
        top_indices = sorted_indices[:top_n]
        
        # Prepare results
        results = [
            (self.business_ids[i], float(similarity_scores[i]))
            for i in top_indices
        ]
        
        return results
    
    
    def vectorize_query(self, query_text: str) -> np.ndarray:
        """
        Vectorize a user query using the fitted TF-IDF vectorizer.
        
        Args:
            query_text (str): Query text to vectorize
            
        Returns:
            np.ndarray: TF-IDF vector representation of query
            
        Raises:
            RuntimeError: If engine is not fitted
        """
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        # Transform the query using the fitted vectorizer
        query_vector = self.vectorizer.transform([query_text.lower()])
        
        return query_vector
    
    
    def get_recommendations_for_query(
        self,
        query_text: str,
        top_n: int = 5
    ) -> List[Tuple[int, float]]:
        """
        Get recommendations based on a user query (new search term).
        
        Args:
            query_text (str): Search query text
            top_n (int): Number of recommendations to return
            
        Returns:
            List[Tuple[int, float]]: List of (business_id, similarity_score) tuples
            
        Raises:
            RuntimeError: If engine is not fitted
        """
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        # Vectorize query
        query_vector = self.vectorize_query(query_text)
        
        # Compute similarity with all businesses
        similarity_scores = cosine_similarity(query_vector, self.tfidf_matrix)[0]
        
        # Sort in descending order
        sorted_indices = np.argsort(similarity_scores)[::-1]
        
        # Get top N
        top_indices = sorted_indices[:top_n]
        
        # Prepare results
        results = [
            (self.business_ids[i], float(similarity_scores[i]))
            for i in top_indices
        ]
        
        return results
    
    
    def get_feature_names(self) -> List[str]:
        """
        Get the feature names from the fitted TF-IDF vectorizer.
        
        Returns:
            List[str]: List of feature names (terms)
            
        Raises:
            RuntimeError: If engine is not fitted
        """
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        
        return self.vectorizer.get_feature_names_out().tolist()
    
    
    def get_engine_stats(self) -> Dict:
        """
        Get statistics about the fitted engine.
        
        Returns:
            Dict: Dictionary containing engine statistics
        """
        if not self.is_fitted:
            return {"status": "Not fitted"}
        
        return {
            "status": "Fitted",
            "num_documents": self.tfidf_matrix.shape[0],
            "num_features": self.tfidf_matrix.shape[1],
            "matrix_sparsity": 1 - (self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])),
            "num_feature_names": len(self.get_feature_names()),
        }


if __name__ == "__main__":
    # Example usage
    from data_pipeline import generate_synthetic_businesses, load_and_clean_data
    
    print("Testing Content-Based Engine...")
    
    # Generate and clean data
    raw_data = generate_synthetic_businesses(100)
    cleaned_data, _ = load_and_clean_data(raw_data)
    
    # Initialize and fit engine
    engine = ContentBasedEngine(max_features=50)
    engine.fit(cleaned_data, metadata_column="metadata")
    
    # Get recommendations for a specific business
    print("\n" + "="*100)
    print("CONTENT-BASED RECOMMENDATIONS")
    print("="*100)
    
    test_business_id = cleaned_data.iloc[0]["business_id"]
    test_business_name = cleaned_data.iloc[0]["name"]
    
    print(f"\nFinding similar businesses to: {test_business_name} (ID: {test_business_id})")
    
    recommendations = engine.get_content_recommendations(test_business_id, top_n=5)
    
    print(f"\nTop 5 Recommendations:")
    for rank, (biz_id, score) in enumerate(recommendations, 1):
        biz_data = cleaned_data[cleaned_data["business_id"] == biz_id].iloc[0]
        print(f"  {rank}. {biz_data['name']} - Similarity: {score:.4f}")
    
    # Get recommendations for a query
    print(f"\n" + "="*100)
    print("QUERY-BASED RECOMMENDATIONS")
    print("="*100)
    
    test_query = "fast food delivery service"
    print(f"\nQuery: '{test_query}'")
    
    query_recommendations = engine.get_recommendations_for_query(test_query, top_n=5)
    
    print(f"\nTop 5 Recommendations:")
    for rank, (biz_id, score) in enumerate(query_recommendations, 1):
        biz_data = cleaned_data[cleaned_data["business_id"] == biz_id].iloc[0]
        print(f"  {rank}. {biz_data['name']} - Similarity: {score:.4f}")
    
    # Engine stats
    print(f"\n" + "="*100)
    print("ENGINE STATISTICS")
    print("="*100)
    stats = engine.get_engine_stats()
    for key, value in stats.items():
        if key == "matrix_sparsity":
            print(f"  {key}: {value:.2%}")
        else:
            print(f"  {key}: {value}")
