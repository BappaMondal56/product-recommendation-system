import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
# %matplotlib inline
plt.style.use("ggplot")


def recommend_simillar_products(product_id, top_k=5):
    load_dotenv()
    url = f"mysql+pymysql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_DATABASE')}"
    engine = create_engine(url)

    productsTable = pd.read_sql_table('products', con=engine)
    products = productsTable[['id', 'name', 'description']]
    products = products.dropna()

    vectorizer = TfidfVectorizer(stop_words='english')
    X1 = vectorizer.fit_transform(products["description"])

    # Fitting K-Means to the dataset
    X=X1
    kmeans = KMeans(n_clusters = 10, init = 'k-means++')
    y_kmeans = kmeans.fit_predict(X)

    # # Optimal clusters is 
    true_k = 10

    model = KMeans(n_clusters=true_k, init='k-means++', max_iter=100, n_init=1)
    model.fit(X1)

    print("Top terms per cluster:")
    order_centroids = model.cluster_centers_.argsort()[:, ::-1]
    terms = vectorizer.get_feature_names_out()
    # for i in range(true_k):
    #     print(f"\nCluster {i}:")
    #     for ind in order_centroids[i, :5]:
    #         print(f"  {terms[ind]}")

    # Step 1: Get product details from ID
    if product_id not in products["id"].values:
        print(f"❌ Product ID {product_id} not found in dataset.")
        return []

    product_row = products[products["id"] == product_id].iloc[0]
    product_name = product_row["name"]
    product_description = product_row["description"]

    # Step 2: Convert the product description to TF-IDF vector
    Y = vectorizer.transform([product_description])

    # Step 3: Predict the cluster for this product
    cluster_id = model.predict(Y)[0]
    print(f"\n🧵 Product Query: {product_name}")
    print(f"🔹 Predicted Cluster: {cluster_id}")

    # Step 4: Get all product indices in the same cluster
    cluster_indices = np.where(model.labels_ == cluster_id)[0]
    cluster_vectors = X1[cluster_indices]
    cluster_products = products.iloc[cluster_indices]

    # Step 5: Compute cosine similarity
    similarities = cosine_similarity(Y, cluster_vectors)[0]

    # Step 6: Sort by similarity (descending)
    sorted_indices = similarities.argsort()[::-1]

    # Step 7: Filter out the same product (by ID)
    recommended_ids = []
    for idx in sorted_indices:
        pid = cluster_products.iloc[idx]["id"]
        if pid != product_id:
            recommended_ids.append(pid)
        if len(recommended_ids) >= top_k:
            break

    # Step 8: Print recommendations
    print("\n👗 Top recommended products:")
    for rid in recommended_ids:
        name = products.loc[products["id"] == rid, "name"].values[0]
        print(f"• {name}")

    # Step 9: Return the list of recommended product IDs
    return recommended_ids        



