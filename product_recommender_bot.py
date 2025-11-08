# product_recommender_bot.py

import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import os

# ================================
#  STEP 1: Load and prepare data
# ================================
print("📦 Loading dataset...")
data = pd.read_csv("flipkart_product_review.csv")

data_review = data[['product_title', 'review']].dropna()
product_list = []

for _, row in data_review.iterrows():
    product_list.append({
        "product_name": row["product_title"],
        "review": row["review"]
    })

# Convert to LangChain Documents
docs = [
    Document(page_content=item["review"], metadata={"product_name": item["product_name"]})
    for item in product_list
]

# =========================================
#  STEP 2: Create embeddings and vector DB
# =========================================
print("⚙️ Creating embeddings and Chroma store...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

# Persist local database folder
persist_dir = "./chroma_store"
os.makedirs(persist_dir, exist_ok=True)

vstore = Chroma(
    collection_name="flipkart",
    embedding_function=embeddings,
    persist_directory=persist_dir
)

if not vstore.get().ids:  # only add if empty
    print("🧠 Adding documents to Chroma...")
    vstore.add_documents(docs)
    vstore.persist()
else:
    print("✅ Existing Chroma database found, skipping re-ingestion.")

retriever = vstore.as_retriever(search_kwargs={"k": 3})

# ================================
#  STEP 3: Initialize LLM
# ================================
print("🚀 Loading Llama3 model via Ollama...")
model = ChatOllama(model="llama3", temperature=0.5)

# ================================
#  STEP 4: Create retriever + chain
# ================================
retriever_prompt = (
    "Given a chat history and the latest user question which might reference context in the chat history, "
    "formulate a standalone question which can be understood without the chat history. "
    "Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", retriever_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

history_aware_retriever = create_history_aware_retriever(model, retriever, contextualize_q_prompt)

PRODUCT_BOT_TEMPLATE = """
You are an expert e-commerce assistant that recommends products based on real customer reviews.
You have access to genuine Flipkart reviews for various products.

Use the following customer reviews (retrieved from the database) to answer the user's query.
Do NOT assume the user wrote any of these reviews.

Focus on giving clear, helpful, and unbiased recommendations 
based on the reviews provided.

If the question is general (not about reviews), 
still answer naturally using your general knowledge.

--- Retrieved Reviews ---
{context}

--- User Question ---
{input}
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", PRODUCT_BOT_TEMPLATE),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

qa_chain = create_stuff_documents_chain(model, qa_prompt)
chain = create_retrieval_chain(history_aware_retriever, qa_chain)

# ================================
#  STEP 5: Add memory for chat
# ================================
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# ================================
#  STEP 6: Interactive chat loop
# ================================
print("\n🤖 Product Recommender Chatbot Ready!")
print("Type your question (or 'exit' to quit)\n")

session_id = "user_session"

while True:
    user_input = input("🧑 You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    response = chain_with_memory.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    )

    print(f"🛍️ Bot: {response['answer']}\n")
