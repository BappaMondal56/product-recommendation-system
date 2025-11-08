from ratings_based_recommender import recommend_products
from simillarity_based_recommender import recommend_simillar_products
# Example call
product_id = 20
recommended_list = recommend_products(product_id)
print("Recommended products for the product:", recommended_list)
similar_products = recommend_simillar_products(product_id, top_k=10)
print("Similar products for the product:", similar_products)