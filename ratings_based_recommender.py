import pandas as pd
from sklearn.decomposition import TruncatedSVD
import numpy as np
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
def recommend_products(product_id, n_components=10, threshold=0.50):
    """
    Recommend similar products based on collaborative filtering using SVD.

    Parameters:
        product_id (int): The product ID for which we want recommendations.
        ratings (pd.DataFrame): DataFrame with columns ['userId', 'productId', 'rating'].
        n_components (int): Number of latent features for SVD (default=10).
        threshold (float): Minimum correlation value for recommendations (default=0.90).

    Returns:
        list: List of recommended product IDs similar to the given product_id.
    """
    load_dotenv()
    url = f"mysql+pymysql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_DATABASE')}"
    engine = create_engine(url)
    ratingsTable= pd.read_sql_table("ratings", con=engine)
    ratings = ratingsTable[['userId', 'productId', 'rating']]
    
    # 1️⃣ Create the user–product rating matrix
    ratings_utility_matrix = ratings.pivot_table(
        values='rating', index='userId', columns='productId', fill_value=0
    )

    # 2️⃣ Transpose (products as rows)
    X = ratings_utility_matrix.T
    # 3️⃣ Apply Truncated SVD
    SVD = TruncatedSVD(n_components=n_components)
    decomposed_matrix = SVD.fit_transform(X)

    # 4️⃣ Calculate correlation matrix between products
    correlation_matrix = np.corrcoef(decomposed_matrix)

    # 5️⃣ Get index mapping
    product_names = list(X.index)

    # Check if product exists
    if product_id not in product_names:
        print(f"❌ Product ID {product_id} not found in the dataset.")
        return []
    
    product_idx = product_names.index(product_id)

    # 6️⃣ Get correlation values for this product
    correlation_product = correlation_matrix[product_idx]

    # 7️⃣ Select highly correlated products
    recommended = list(X.index[correlation_product > threshold])

    # 8️⃣ Remove the product itself
    if product_id in recommended:
        recommended.remove(product_id)

    avg_ratings = ratings.groupby('productId')['rating'].mean()
    recommended = [pid for pid in recommended if avg_ratings[pid] >= 3.0]
    # Sort the filtered products by average rating (descending)
    recommended = sorted(
    recommended,
    key=lambda pid: avg_ratings[pid],
    reverse=True
    )

    

    return recommended