"""
Evaluation Framework - Top-N Metrics for Recommendation Systems
================================================================
This module implements evaluation metrics for ranking-based systems:
- Precision@K
- Recall@K
- Hit Ratio@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)

Author: ML Group
Version: 1.0.0
"""

import numpy as np
from typing import List, Set, Tuple, Dict
import math


class RecommendationEvaluator:
    """
    Evaluator for ranking and recommendation systems using Top-N metrics.
    """
    
    @staticmethod
    def precision_at_k(
        recommended_ids: List[int],
        ground_truth_ids: Set[int],
        k: int
    ) -> float:
        """
        Calculate Precision@K metric.
        
        Precision@K = (Number of relevant items in Top-K) / K
        
        Measures the proportion of recommended items that are actually relevant.
        Higher is better. Range: [0, 1]
        
        Args:
            recommended_ids (List[int]): List of recommended business IDs (ordered)
            ground_truth_ids (Set[int]): Set of relevant business IDs
            k (int): Cutoff position
            
        Returns:
            float: Precision@K score
        """
        if k <= 0:
            return 0.0
        
        # Get top-k recommendations
        top_k_recs = set(recommended_ids[:k])
        
        # Count relevant items in top-k
        relevant_count = len(top_k_recs & ground_truth_ids)
        
        # Precision = relevant / total recommended
        precision = relevant_count / k
        
        return precision
    
    
    @staticmethod
    def recall_at_k(
        recommended_ids: List[int],
        ground_truth_ids: Set[int],
        k: int
    ) -> float:
        """
        Calculate Recall@K metric.
        
        Recall@K = (Number of relevant items in Top-K) / (Total relevant items)
        
        Measures the proportion of relevant items that are included in Top-K.
        Higher is better. Range: [0, 1]
        
        Args:
            recommended_ids (List[int]): List of recommended business IDs (ordered)
            ground_truth_ids (Set[int]): Set of relevant business IDs
            k (int): Cutoff position
            
        Returns:
            float: Recall@K score
        """
        if len(ground_truth_ids) == 0:
            return 0.0
        
        # Get top-k recommendations
        top_k_recs = set(recommended_ids[:k])
        
        # Count relevant items in top-k
        relevant_count = len(top_k_recs & ground_truth_ids)
        
        # Recall = relevant / total relevant
        recall = relevant_count / len(ground_truth_ids)
        
        return recall
    
    
    @staticmethod
    def hit_ratio_at_k(
        recommended_ids: List[int],
        ground_truth_ids: Set[int],
        k: int
    ) -> float:
        """
        Calculate Hit Ratio@K metric.
        
        Hit Ratio@K = 1 if at least one relevant item in Top-K, else 0
        
        Binary metric: either there's a hit or there isn't.
        Useful for measuring if the system can find at least one relevant item.
        Range: [0, 1]
        
        Args:
            recommended_ids (List[int]): List of recommended business IDs (ordered)
            ground_truth_ids (Set[int]): Set of relevant business IDs
            k (int): Cutoff position
            
        Returns:
            float: Hit Ratio@K score (0 or 1)
        """
        # Get top-k recommendations
        top_k_recs = set(recommended_ids[:k])
        
        # Check if there's any intersection
        hit = 1 if (top_k_recs & ground_truth_ids) else 0
        
        return float(hit)
    
    
    @staticmethod
    def mean_reciprocal_rank_at_k(
        recommended_ids: List[int],
        ground_truth_ids: Set[int],
        k: int
    ) -> float:
        """
        Calculate Mean Reciprocal Rank@K metric.
        
        MRR@K = 1 / rank_of_first_relevant_item (if found in Top-K, else 0)
        
        Measures how early the first relevant item appears.
        Ideal: 1 (relevant item at rank 1)
        Range: [0, 1]
        
        Args:
            recommended_ids (List[int]): List of recommended business IDs (ordered)
            ground_truth_ids (Set[int]): Set of relevant business IDs
            k (int): Cutoff position
            
        Returns:
            float: MRR@K score
        """
        # Check top-k items
        for rank, item_id in enumerate(recommended_ids[:k], 1):
            if item_id in ground_truth_ids:
                return 1.0 / rank
        
        # No relevant item found
        return 0.0
    
    
    @staticmethod
    def normalized_discounted_cumulative_gain_at_k(
        recommended_ids: List[int],
        ground_truth_ids: Set[int],
        k: int
    ) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@K (NDCG@K).
        
        DCG@K = Σ(relevance(i) / log2(i+1)) for i=1 to K
        NDCG@K = DCG@K / IDCG@K
        
        where:
        - relevance(i) = 1 if item is relevant, 0 otherwise
        - IDCG = DCG of ideal ranking (all relevant items first)
        
        NDCG@K normalizes DCG to [0, 1] range, where 1 is perfect ranking.
        Range: [0, 1]
        
        Args:
            recommended_ids (List[int]): List of recommended business IDs (ordered)
            ground_truth_ids (Set[int]): Set of relevant business IDs
            k (int): Cutoff position
            
        Returns:
            float: NDCG@K score
        """
        # Calculate DCG
        dcg = 0.0
        for rank, item_id in enumerate(recommended_ids[:k], 1):
            relevance = 1 if item_id in ground_truth_ids else 0
            dcg += relevance / math.log2(rank + 1)
        
        # Calculate IDCG (ideal DCG)
        idcg = 0.0
        num_relevant = min(len(ground_truth_ids), k)
        for rank in range(1, num_relevant + 1):
            idcg += 1.0 / math.log2(rank + 1)
        
        # Calculate NDCG
        if idcg == 0:
            ndcg = 0.0
        else:
            ndcg = dcg / idcg
        
        return ndcg
    
    
    @staticmethod
    def evaluate_batch(
        recommendations_list: List[List[int]],
        ground_truth_list: List[Set[int]],
        k: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate multiple test cases and compute average metrics.
        
        Args:
            recommendations_list (List[List[int]]): List of recommendation lists
            ground_truth_list (List[Set[int]]): List of ground truth sets
            k (int): Cutoff position
            
        Returns:
            Dict[str, float]: Dictionary of average metrics
            
        Raises:
            ValueError: If list lengths don't match
        """
        if len(recommendations_list) != len(ground_truth_list):
            raise ValueError("Recommendations and ground truth lists must have same length")
        
        if len(recommendations_list) == 0:
            return {}
        
        # Initialize accumulators
        precision_scores = []
        recall_scores = []
        hit_ratio_scores = []
        mrr_scores = []
        ndcg_scores = []
        
        # Evaluate each test case
        for recommendations, ground_truth in zip(recommendations_list, ground_truth_list):
            precision_scores.append(
                RecommendationEvaluator.precision_at_k(recommendations, ground_truth, k)
            )
            recall_scores.append(
                RecommendationEvaluator.recall_at_k(recommendations, ground_truth, k)
            )
            hit_ratio_scores.append(
                RecommendationEvaluator.hit_ratio_at_k(recommendations, ground_truth, k)
            )
            mrr_scores.append(
                RecommendationEvaluator.mean_reciprocal_rank_at_k(recommendations, ground_truth, k)
            )
            ndcg_scores.append(
                RecommendationEvaluator.normalized_discounted_cumulative_gain_at_k(
                    recommendations, ground_truth, k
                )
            )
        
        # Calculate averages
        return {
            "precision_at_k": np.mean(precision_scores),
            "recall_at_k": np.mean(recall_scores),
            "hit_ratio_at_k": np.mean(hit_ratio_scores),
            "mrr_at_k": np.mean(mrr_scores),
            "ndcg_at_k": np.mean(ndcg_scores),
            "num_test_cases": len(recommendations_list),
        }
    
    
    @staticmethod
    def print_evaluation_report(
        metrics: Dict[str, float],
        k: int = 5
    ) -> None:
        """
        Pretty print evaluation metrics.
        
        Args:
            metrics (Dict[str, float]): Metrics dictionary from evaluate_batch
            k (int): Cutoff position
        """
        print(f"\n{'='*70}")
        print(f"EVALUATION REPORT - Top-{k} Recommendations")
        print(f"{'='*70}")
        
        print(f"\nTest Cases: {int(metrics.get('num_test_cases', 0))}")
        print(f"\nMetrics @ K={k}:")
        print(f"  • Precision@K  : {metrics.get('precision_at_k', 0):.4f}")
        print(f"  • Recall@K     : {metrics.get('recall_at_k', 0):.4f}")
        print(f"  • Hit Ratio@K  : {metrics.get('hit_ratio_at_k', 0):.4f}")
        print(f"  • MRR@K        : {metrics.get('mrr_at_k', 0):.4f}")
        print(f"  • NDCG@K       : {metrics.get('ndcg_at_k', 0):.4f}")
        
        print(f"\n{'='*70}\n")


if __name__ == "__main__":
    # Mock evaluation example
    print("Recommendation System Evaluation Demo")
    print("="*70)
    
    # Simulate 10 test cases
    test_cases = []
    
    # Test Case 1: Perfect recommendation
    test_cases.append({
        "recommendations": [1, 2, 3, 4, 5],
        "ground_truth": {1, 2, 3}
    })
    
    # Test Case 2: No relevant items in top-5
    test_cases.append({
        "recommendations": [10, 11, 12, 13, 14],
        "ground_truth": {1, 2, 3}
    })
    
    # Test Case 3: Partial match
    test_cases.append({
        "recommendations": [1, 4, 5, 6, 7],
        "ground_truth": {1, 2, 3}
    })
    
    # Test Case 4: Single relevant item early
    test_cases.append({
        "recommendations": [1, 10, 11, 12, 13],
        "ground_truth": {1, 2, 3}
    })
    
    # Test Case 5: Multiple test variations
    for i in range(5, 10):
        test_cases.append({
            "recommendations": list(range(i*10, i*10+5)),
            "ground_truth": {i*10, i*10+1, i*10+2, i*10+3}
        })
    
    # Separate recommendations and ground truth
    recommendations_list = [tc["recommendations"] for tc in test_cases]
    ground_truth_list = [tc["ground_truth"] for tc in test_cases]
    
    # Evaluate
    evaluator = RecommendationEvaluator()
    metrics = evaluator.evaluate_batch(recommendations_list, ground_truth_list, k=5)
    
    # Print results
    evaluator.print_evaluation_report(metrics, k=5)
    
    # Detailed evaluation for first test case
    print("\nDetailed Evaluation - Test Case 1:")
    print("-" * 70)
    rec = recommendations_list[0]
    gt = ground_truth_list[0]
    
    print(f"Recommendations: {rec}")
    print(f"Ground Truth   : {gt}")
    print()
    
    precision = evaluator.precision_at_k(rec, gt, 5)
    recall = evaluator.recall_at_k(rec, gt, 5)
    hit_ratio = evaluator.hit_ratio_at_k(rec, gt, 5)
    mrr = evaluator.mean_reciprocal_rank_at_k(rec, gt, 5)
    ndcg = evaluator.normalized_discounted_cumulative_gain_at_k(rec, gt, 5)
    
    print(f"Precision@5 : {precision:.4f}")
    print(f"Recall@5    : {recall:.4f}")
    print(f"Hit Ratio@5 : {hit_ratio:.4f}")
    print(f"MRR@5       : {mrr:.4f}")
    print(f"NDCG@5      : {ndcg:.4f}")
