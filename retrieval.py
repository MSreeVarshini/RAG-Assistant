from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

VECTORSTORE_PATH = "app/vectorstore"

def load_vectorstore(vectorstore_path=VECTORSTORE_PATH):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        vectorstore_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db

def retrieve_chunks(query, top_k=3):
    db = load_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": top_k})
    results = retriever.invoke(query)  # Modern LangChain API
    return results

if __name__ == "__main__":
    print("Type your question (type 'exit' to quit):")
    while True:
        user_query = input("Q: ")
        if user_query.strip().lower() == "exit":
            break
        docs = retrieve_chunks(user_query)
        print(f"\nTop {len(docs)} results:\n" + "="*40)
        for i, doc in enumerate(docs, 1):
            print(f"\nChunk {i}:\n{doc.page_content[:500]}\n" + "-"*20)