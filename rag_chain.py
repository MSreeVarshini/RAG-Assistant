import os
import sys
from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

# Add app directory to path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from config import GROQ_API_KEY

VECTORSTORE_PATH = os.path.join(APP_DIR, "vectorstore")

# Custom prompt for concise answers
CUSTOM_PROMPT_TEMPLATE = """Use the following pieces of context to answer the question concisely and clearly. Keep your answer brief and to the point. Avoid verbose explanations or unnecessary formatting.

Context:
{context}

Question: {question}

Answer:"""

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

def build_qa_agent():
    """Build RAG Agent with tool calling"""
    db = load_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": 3})

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile", 
        temperature=0.2
    )

    # Define retrieval tool
    @tool
    def retrieve_documents(query: str) -> str:
        """Retrieve relevant documents from the knowledge base based on the query."""
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant documents found for this query."
        
        result = []
        for i, doc in enumerate(docs, 1):
            result.append(f"Document {i}:\n{doc.page_content}")
        return "\n\n".join(result)

    tools = [retrieve_documents]
    
    # Create ReAct agent using LangGraph
    agent_executor = create_react_agent(
        llm,
        tools
    )
    
    return agent_executor

# Deprecated: kept for backward compatibility
def build_qa_chain():
    """Wrapper for backward compatibility - returns agent as chain"""
    return build_qa_agent()

def interactive_qa():
    """Interactive CLI interface for the RAG agent"""
    from langchain_core.messages import HumanMessage
    
    agent = build_qa_agent()
    print("\n=== RAG Agent (Conversational) ===")
    print("Ask a question about your PDF (type 'exit' to quit):")
    print("=" * 40 + "\n")
    
    while True:
        question = input("Q: ").strip()
        if question.lower() == "exit":
            print("Goodbye!")
            break
        if not question:
            continue
            
        try:
            print("\n[Agent thinking...]\n")
            # LangGraph expects messages format
            result = agent.invoke({"messages": [HumanMessage(content=question)]})
            
            # Extract the final answer from agent output
            if result.get("messages"):
                final_message = result["messages"][-1]
                print("\n[Agent Output]:")
                print(final_message.content)
            else:
                print("\n[Agent Output]:")
                print("No response generated")
            print("\n" + "=" * 40 + "\n")
        except Exception as e:
            print(f"[ERROR] {e}\n")

if __name__ == "__main__":
    interactive_qa()