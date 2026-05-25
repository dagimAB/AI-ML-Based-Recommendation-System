"""
Data Pipeline Module - Synthetic Data Generation for Ethiopian Businesses
===========================================================================
This module generates a synthetic dataset of informal Ethiopian businesses
and provides data cleaning utilities for the recommendation system.

Author: ML Group
Version: 1.0.0
"""

import pandas as pd
import numpy as np
from typing import Tuple
import random

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Constants for data generation
ADDIS_ABABA_CENTER_LAT = 9.0320  # Addis Ababa latitude
ADDIS_ABABA_CENTER_LON = 38.7469  # Addis Ababa longitude
LAT_RANGE = (9.00, 9.03)  # Latitude range for randomization
LON_RANGE = (38.74, 38.78)  # Longitude range for randomization

SUBCITIES = ["Bole", "Arada", "Lideta"]

BUSINESS_CATEGORIES = {
    "Food Delivery": [
        "Fast food kiosk with injera and shiro",
        "Local café serving Ethiopian coffee and pastries",
        "Street vendor with grilled meat and vegetables",
        "Home-based catering for doro wot and kitfo",
        "Juice bar with tropical Ethiopian fruits",
    ],
    "Repair Service": [
        "Mobile phone repair specialist using local parts",
        "Motorcycle maintenance and tire repair",
        "Shoe cobbler with leather work",
        "Watch and electronics repair technician",
        "Bicycle repair and spare parts shop",
    ],
    "Retail": [
        "General goods store with household items",
        "Clothing boutique with local designs",
        "Electronics and mobile accessories retailer",
        "Book shop and stationery supplies",
        "Beauty and personal care product seller",
    ],
    "Barbershop": [
        "Traditional barber with hot shaving service",
        "Modern salon with haircut and styling",
        "Unisex salon with hair and beauty services",
        "Barber shop with beard grooming and massage",
        "Hair braiding specialist with traditional styles",
    ],
}


def generate_synthetic_businesses(num_businesses: int = 100) -> pd.DataFrame:
    """
    Generate a synthetic dataset of informal Ethiopian businesses.
    
    Args:
        num_businesses (int): Number of businesses to generate. Default: 100
        
    Returns:
        pd.DataFrame: DataFrame with columns [business_id, name, category, 
                      description, sub_city, latitude, longitude]
    """
    businesses = []
    
    for business_id in range(1, num_businesses + 1):
        # Randomly select category
        category = random.choice(list(BUSINESS_CATEGORIES.keys()))
        
        # Get description from the category's predefined list
        description = random.choice(BUSINESS_CATEGORIES[category])
        
        # Generate business name
        business_names = [
            f"Adey's {category}",
            f"Desta {category}",
            f"Meaza's {category}",
            f"Hailu & Sons {category}",
            f"Gela's Shop",
            f"Zeme's Service",
            f"Tewodros {category}",
            f"{category} House",
            f"Local {category} Hub",
            f"Quick {category}",
        ]
        name = f"{random.choice(business_names)} #{business_id % 10}"
        
        # Generate random coordinates within Addis Ababa
        latitude = np.random.uniform(LAT_RANGE[0], LAT_RANGE[1])
        longitude = np.random.uniform(LON_RANGE[0], LON_RANGE[1])
        
        # Randomly assign subcity
        sub_city = random.choice(SUBCITIES)
        
        businesses.append({
            "business_id": business_id,
            "name": name,
            "category": category,
            "description": description,
            "sub_city": sub_city,
            "latitude": latitude,
            "longitude": longitude,
        })
    
    return pd.DataFrame(businesses)


def load_and_clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean and preprocess the business data.
    
    Operations:
    1. Lowercase all text fields
    2. Fill missing values
    3. Create combined 'metadata' feature for text vectorization
    4. Remove duplicates
    5. Reset index
    
    Args:
        df (pd.DataFrame): Raw business dataframe
        
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Cleaned dataframe and metadata dataframe
    """
    # Create a copy to avoid modifying original
    cleaned_df = df.copy()
    
    # Lowercase text columns
    text_columns = ["name", "category", "description"]
    for col in text_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].str.lower()
    
    # Handle missing values
    cleaned_df = cleaned_df.fillna({
        "name": "unknown business",
        "category": "general",
        "description": "informal business",
    })
    
    # Create combined metadata feature for text vectorization
    # This combines category and description for richer context
    cleaned_df["metadata"] = (
        cleaned_df["category"].str.strip() + " " +
        cleaned_df["description"].str.strip()
    )
    
    # Remove any potential duplicates based on business_id
    cleaned_df = cleaned_df.drop_duplicates(subset=["business_id"], keep="first")
    
    # Reset index
    cleaned_df = cleaned_df.reset_index(drop=True)
    
    # Create metadata dataframe for reference
    metadata_df = cleaned_df[["business_id", "metadata"]].copy()
    
    print(f"✓ Data Cleaning Complete")
    print(f"  - Total businesses: {len(cleaned_df)}")
    print(f"  - Categories: {cleaned_df['category'].nunique()}")
    print(f"  - Sub-cities: {cleaned_df['sub_city'].nunique()}")
    print(f"  - Columns: {list(cleaned_df.columns)}")
    
    return cleaned_df, metadata_df


def display_sample_data(df: pd.DataFrame, num_samples: int = 5) -> None:
    """
    Display sample businesses in a formatted way.
    
    Args:
        df (pd.DataFrame): Business dataframe
        num_samples (int): Number of samples to display
    """
    print(f"\n{'='*100}")
    print(f"SAMPLE BUSINESSES (First {num_samples} records)")
    print(f"{'='*100}")
    
    sample_df = df.head(num_samples).copy()
    
    for idx, row in sample_df.iterrows():
        print(f"\n[ID: {row['business_id']}] {row['name'].upper()}")
        print(f"  Category    : {row['category']}")
        print(f"  Sub-city    : {row['sub_city']}")
        print(f"  Description : {row['description']}")
        print(f"  Location    : ({row['latitude']:.4f}, {row['longitude']:.4f})")


if __name__ == "__main__":
    # Generate synthetic data
    print("Generating synthetic business data...")
    raw_data = generate_synthetic_businesses(num_businesses=100)
    
    # Clean data
    print("\nCleaning data...")
    cleaned_data, metadata = load_and_clean_data(raw_data)
    
    # Display samples
    display_sample_data(cleaned_data)
    
    # Save to CSV for inspection
    cleaned_data.to_csv("businesses.csv", index=False)
    print(f"\n✓ Data saved to 'businesses.csv'")
    print(f"✓ Data shape: {cleaned_data.shape}")
