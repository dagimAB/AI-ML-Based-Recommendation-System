"""
Location-Aware Hybrid Ranker - Geographic Proximity & Content Fusion
=====================================================================
This module implements location-based filtering using the Haversine formula
and combines it with content-based similarity for a hybrid ranking system.

Author: ML Group
Version: 1.0.0
"""

import math
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from engine import ContentBasedEngine


class HybridRanker:
    """
    Hybrid recommendation ranker combining:
    1. Content-Based Filtering (TF-IDF similarity)
    2. Geographic Proximity (Haversine distance)
    """
    
    # Earth's radius in kilometers
    EARTH_RADIUS_KM = 6371.0
    
    # Default weights for hybrid scoring
    DEFAULT_CONTENT_WEIGHT = 0.7
    DEFAULT_DISTANCE_WEIGHT = 0.3
    
    # Maximum search radius in kilometers
    MAX_SEARCH_RADIUS_KM = 5.0
    
    def __init__(
        self,
        engine: ContentBasedEngine,
        df: pd.DataFrame,
        content_weight: float = DEFAULT_CONTENT_WEIGHT,
        distance_weight: float = DEFAULT_DISTANCE_WEIGHT,
        max_radius_km: float = MAX_SEARCH_RADIUS_KM
    ):
        """
        Initialize the Hybrid Ranker.
        
        Args:
            engine (ContentBasedEngine): Fitted content-based engine
            df (pd.DataFrame): Business dataframe with location info
            content_weight (float): Weight for content similarity (0-1)
            distance_weight (float): Weight for distance penalty (0-1)
            max_radius_km (float): Maximum search radius in kilometers
            
        Raises:
            ValueError: If weights don't sum to 1 or engine not fitted
        """
        if not engine.is_fitted:
            raise ValueError("ContentBasedEngine must be fitted first")
        
        weight_sum = content_weight + distance_weight
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(
                f"Weights must sum to 1.0. Got {content_weight} + {distance_weight} = {weight_sum}"
            )
        
        self.engine = engine
        self.df = df.copy()
        self.content_weight = content_weight
        self.distance_weight = distance_weight
        self.max_radius_km = max_radius_km
        
        print(f"✓ Hybrid Ranker initialized")
        print(f"  - Content weight: {content_weight}")
        print(f"  - Distance weight: {distance_weight}")
        print(f"  - Max search radius: {max_radius_km} km")
    
    
    @staticmethod
    def haversine_distance(
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float
    ) -> float:
        """
        Calculate the great-circle distance between two points on Earth.
        
        Uses the Haversine formula to compute the shortest distance between
        two geographic coordinates.
        
        Formula:
            a = sin²(Δlat/2) + cos(lat1) * cos(lat2) * sin²(Δlon/2)
            c = 2 * atan2(√a, √(1−a))
            d = R * c
        
        where R is Earth's radius (6371 km)
        
        Args:
            lat1 (float): User latitude in degrees
            lon1 (float): User longitude in degrees
            lat2 (float): Business latitude in degrees
            lon2 (float): Business longitude in degrees
            
        Returns:
            float: Distance in kilometers
        """
        # Convert degrees to radians
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        
        # Differences
        delta_lat = lat2_rad - lat1_rad
        delta_lon = lon2_rad - lon1_rad
        
        # Haversine formula
        a = (
            math.sin(delta_lat / 2) ** 2 +
            math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon / 2) ** 2
        )
        
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        distance = HybridRanker.EARTH_RADIUS_KM * c
        
        return distance
    
    
    def compute_distances(
        self,
        user_lat: float,
        user_lon: float
    ) -> np.ndarray:
        """
        Compute distances from user to all businesses.
        
        Args:
            user_lat (float): User latitude
            user_lon (float): User longitude
            
        Returns:
            np.ndarray: Array of distances in km
        """
        distances = np.array([
            self.haversine_distance(
                user_lat, user_lon,
                row["latitude"], row["longitude"]
            )
            for _, row in self.df.iterrows()
        ])
        
        return distances
    
    
    def normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        Normalize scores to [0, 1] range using min-max scaling.
        
        Args:
            scores (np.ndarray): Raw scores
            
        Returns:
            np.ndarray: Normalized scores
        """
        if len(scores) == 0:
            return scores
        
        min_score = np.min(scores)
        max_score = np.max(scores)
        
        # Handle case where all scores are the same
        if max_score - min_score == 0:
            return np.ones_like(scores)
        
        normalized = (scores - min_score) / (max_score - min_score)
        return normalized
    
    
    def compute_hybrid_scores(
        self,
        content_scores: np.ndarray,
        distances: np.ndarray
    ) -> np.ndarray:
        """
        Compute final hybrid scores combining content and distance.
        
        Formula:
            Final_Score = (w1 * content_sim) - (w2 * distance_penalty)
        
        where distance_penalty = normalized_distance (0 if within max_radius)
        
        Args:
            content_scores (np.ndarray): Content similarity scores [0-1]
            distances (np.ndarray): Distances in kilometers
            
        Returns:
            np.ndarray: Hybrid scores (higher is better)
        """
        # Normalize content scores
        normalized_content = self.normalize_scores(content_scores)
        
        # Normalize distances and create penalty
        normalized_distances = self.normalize_scores(distances)
        
        # Compute hybrid score
        hybrid_scores = (
            self.content_weight * normalized_content -
            self.distance_weight * normalized_distances
        )
        
        return hybrid_scores
    
    
    def recommend_nearby_businesses(
        self,
        user_lat: float,
        user_lon: float,
        query_text: str,
        top_k: int = 5,
        apply_radius_filter: bool = True
    ) -> List[Dict]:
        """
        Main recommendation function combining content and location.
        
        This function:
        1. Vectorizes the user's query text
        2. Computes text similarity scores for all businesses
        3. Calculates distances to all businesses
        4. Filters businesses outside max_radius (optional)
        5. Computes hybrid scores
        6. Sorts by score and returns Top-K
        
        Args:
            user_lat (float): User latitude
            user_lon (float): User longitude
            query_text (str): Search query
            top_k (int): Number of recommendations to return
            apply_radius_filter (bool): Filter out businesses beyond max_radius
            
        Returns:
            List[Dict]: List of recommendation dictionaries containing:
                - business_id
                - name
                - category
                - description
                - sub_city
                - latitude
                - longitude
                - content_similarity
                - distance_km
                - hybrid_score
                - rank
        """
        # Get content-based recommendations
        content_scores_list = self.engine.get_recommendations_for_query(
            query_text,
            top_n=len(self.df)  # Get all for initial ranking
        )
        
        # Create content score array in business order
        content_scores = np.zeros(len(self.df))
        for business_id, score in content_scores_list:
            idx = np.where(self.engine.business_ids == business_id)[0][0]
            content_scores[idx] = score
        
        # Compute distances
        distances = self.compute_distances(user_lat, user_lon)
        
        # Apply radius filter if enabled
        valid_mask = np.ones(len(self.df), dtype=bool)
        if apply_radius_filter:
            valid_mask = distances <= self.max_radius_km
        
        # Compute hybrid scores
        hybrid_scores = self.compute_hybrid_scores(content_scores, distances)
        
        # Create results DataFrame
        results = []
        for idx, row in self.df.iterrows():
            if valid_mask[idx]:
                results.append({
                    "business_id": int(row["business_id"]),
                    "name": row["name"],
                    "category": row["category"],
                    "description": row["description"],
                    "sub_city": row["sub_city"],
                    "latitude": row["latitude"],
                    "longitude": row["longitude"],
                    "content_similarity": float(content_scores[idx]),
                    "distance_km": float(distances[idx]),
                    "hybrid_score": float(hybrid_scores[idx]),
                })
        
        # Sort by hybrid score descending
        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        
        # Add rank and return top_k
        for rank, result in enumerate(results[:top_k], 1):
            result["rank"] = rank
        
        return results[:top_k]
    
    
    def get_ranker_config(self) -> Dict:
        """
        Get current ranker configuration.
        
        Returns:
            Dict: Configuration parameters
        """
        return {
            "content_weight": self.content_weight,
            "distance_weight": self.distance_weight,
            "max_search_radius_km": self.max_radius_km,
            "num_businesses": len(self.df),
            "earth_radius_km": self.EARTH_RADIUS_KM,
        }


if __name__ == "__main__":
    # Example usage
    from data_pipeline import generate_synthetic_businesses, load_and_clean_data
    
    print("Testing Hybrid Ranker...")
    
    # Generate and clean data
    raw_data = generate_synthetic_businesses(100)
    cleaned_data, _ = load_and_clean_data(raw_data)
    
    # Initialize and fit engine
    engine = ContentBasedEngine(max_features=50)
    engine.fit(cleaned_data, metadata_column="metadata")
    
    # Initialize ranker
    ranker = HybridRanker(
        engine=engine,
        df=cleaned_data,
        content_weight=0.7,
        distance_weight=0.3,
        max_radius_km=5.0
    )
    
    # Test recommendation
    print("\n" + "="*100)
    print("HYBRID RECOMMENDATIONS")
    print("="*100)
    
    user_lat = 9.0250
    user_lon = 38.7460
    query = "fast food delivery"
    
    print(f"\nUser Location: ({user_lat:.4f}, {user_lon:.4f})")
    print(f"Search Query: '{query}'")
    print(f"Search Radius: 5 km\n")
    
    recommendations = ranker.recommend_nearby_businesses(
        user_lat=user_lat,
        user_lon=user_lon,
        query_text=query,
        top_k=5,
        apply_radius_filter=True
    )
    
    print(f"Found {len(recommendations)} recommendations:\n")
    for rec in recommendations:
        print(f"  [{rec['rank']}] {rec['name']}")
        print(f"      Category: {rec['category']}")
        print(f"      Distance: {rec['distance_km']:.2f} km")
        print(f"      Content Similarity: {rec['content_similarity']:.4f}")
        print(f"      Hybrid Score: {rec['hybrid_score']:.4f}")
        print()
