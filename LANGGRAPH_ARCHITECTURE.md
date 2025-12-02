# LangGraph Architecture for RAG Assistant

## System Overview

Your RAG Assistant uses **LangGraph's ReAct (Reasoning + Acting) pattern** to create an intelligent agent that:
1. **Reasons** about whether to retrieve documents
2. **Acts** by calling the retrieve_documents tool
3. **Observes** the retrieved context
4. **Thinks** about the best answer
5. **Responds** with accurate information

## Architecture Diagram

```
┌────────────────────────────────────────────────────────────────────────────┐
│                         USER QUERY FLOW                                    │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│                    ┌──────────────────────────┐                           │
│                    │    USER INPUT            │                           │
│                    │  "What is RAG?"          │                           │
│                    └────────────┬─────────────┘                           │
│                                 │                                         │
│                                 ▼                                         │
│                    ┌──────────────────────────┐                           │
│                    │   FastAPI Endpoint       │                           │
│                    │   POST /ask              │                           │
│                    └────────────┬─────────────┘                           │
│                                 │                                         │
│                                 ▼                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                   LANGGRAPH REACT AGENT                             │  │
│  │                                                                     │  │
│  │  ┌─────────────────────────────────────────────────────────────┐   │  │
│  │  │ AGENT STATE GRAPH                                           │   │  │
│  │  │                                                             │   │  │
│  │  │  Input: {messages: [HumanMessage("What is RAG?")]}        │   │  │
│  │  │  Tools: [retrieve_documents]                              │   │  │
│  │  │  LLM: llama-3.3-70b-versatile (Groq)                      │   │  │
│  │  │  Embeddings: all-MiniLM-L6-v2 (384-dim)                   │   │  │
│  │  └────────────────────┬────────────────────────────────────────┘   │  │
│  │                       │                                             │  │
│  │                       ▼                                             │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │ STEP 1: LLM REASONING                                        │  │  │
│  │  │                                                              │  │  │
│  │  │ Model: llama-3.3-70b-versatile                              │  │  │
│  │  │ Temperature: 0.2 (deterministic)                            │  │  │
│  │  │                                                              │  │  │
│  │  │ Thought Process:                                            │  │  │
│  │  │ "I need to search for information about RAG..."            │  │  │
│  │  │ Decision: Use retrieve_documents tool                       │  │  │
│  │  └────────────────────┬─────────────────────────────────────────┘  │  │
│  │                       │                                             │  │
│  │                       ▼                                             │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │ STEP 2: TOOL INVOCATION                                      │  │  │
│  │  │                                                              │  │  │
│  │  │ Tool: retrieve_documents(query="What is RAG?")            │  │  │
│  │  │                                                              │  │  │
│  │  │ @tool decorator activation:                                 │  │  │
│  │  │ def retrieve_documents(query: str) -> str:                 │  │  │
│  │  │     docs = retriever.invoke(query)                         │  │  │
│  │  │     return formatted_chunks                                │  │  │
│  │  └────────────────────┬─────────────────────────────────────────┘  │  │
│  │                       │                                             │  │
│  │                       ▼                                             │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │ STEP 3: DOCUMENT RETRIEVAL                                   │  │  │
│  │  │                                                              │  │  │
│  │  │ ┌────────────────────────────────────────────────────────┐  │  │  │
│  │  │ │ Query Embedding:                                       │  │  │  │
│  │  │ │ - Encode "What is RAG?"                               │  │  │  │
│  │  │ │ - Model: all-MiniLM-L6-v2                             │  │  │  │
│  │  │ │ - Output: 384-dimensional vector                       │  │  │  │
│  │  │ │                                                        │  │  │  │
│  │  │ │ Vector Search (FAISS):                                 │  │  │  │
│  │  │ │ - Index Type: Flat (exhaustive search)                │  │  │  │
│  │  │ │ - Metric: Cosine Similarity (default)                │  │  │  │
│  │  │ │ - k: 3 (retrieve top 3 chunks)                        │  │  │  │
│  │  │ │                                                        │  │  │  │
│  │  │ │ Retrieved Documents:                                   │  │  │  │
│  │  │ │ [Chunk 1] "RAG combines retrieval and generation..."  │  │  │  │
│  │  │ │ [Chunk 2] "Vector stores enable semantic search..."   │  │  │  │
│  │  │ │ [Chunk 3] "Embeddings capture document meaning..."    │  │  │  │
│  │  │ └────────────────────────────────────────────────────────┘  │  │  │
│  │  └────────────────────┬─────────────────────────────────────────┘  │  │
│  │                       │                                             │  │
│  │                       ▼                                             │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │ STEP 4: CONTEXT INJECTION                                    │  │  │
│  │  │                                                              │  │  │
│  │  │ Observation: [Retrieved chunks formatted as context]        │  │  │
│  │  │ Agent receives observation and updates state                │  │  │
│  │  └────────────────────┬─────────────────────────────────────────┘  │  │
│  │                       │                                             │  │
│  │                       ▼                                             │  │
│  │  ┌──────────────────────────────────────────────────────────────┐  │  │
│  │  │ STEP 5: FINAL REASONING & RESPONSE GENERATION                │  │  │
│  │  │                                                              │  │  │
│  │  │ LLM re-evaluates with context:                              │  │  │
│  │  │ "Based on the retrieved documents, RAG is a system         │  │  │
│  │  │  that combines retrieval and generation techniques..."     │  │  │
│  │  │                                                              │  │  │
│  │  │ Final Answer: [Complete, contextual response]              │  │  │
│  │  │                                                              │  │  │
│  │  │ Stop Condition: No more tool calls needed                  │  │  │
│  │  └────────────────────┬─────────────────────────────────────────┘  │  │
│  │                       │                                             │  │
│  └───────────────────────┼─────────────────────────────────────────────┘  │
│                          │                                               │
│                          ▼                                               │
│              ┌──────────────────────────┐                               │
│              │  RESPONSE TO USER        │                               │
│              │  "RAG is a technique..." │                               │
│              └──────────────────────────┘                               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Code Implementation

### 1. Agent Setup (rag_chain.py)

```python
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

def build_qa_agent():
    """Build RAG Agent using LangGraph ReAct pattern"""
    
    # Load vector database
    db = load_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": 3})
    
    # Initialize LLM
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile", 
        temperature=0.2  # Deterministic for factual answers
    )
    
    # Define tool for agent
    @tool
    def retrieve_documents(query: str) -> str:
        """Search the knowledge base for relevant document chunks.
        
        Args:
            query: The user's question to search for in documents
            
        Returns:
            Formatted string of relevant document chunks
        """
        # FAISS retrieval with cosine similarity (default metric)
        docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant documents found."
        
        # Format retrieved chunks
        return "\n\n".join([
            f"Document {i+1}:\n{doc.page_content}" 
            for i, doc in enumerate(docs)
        ])
    
    tools = [retrieve_documents]
    
    # System prompt guiding agent behavior
    system_prompt = """You are a helpful AI assistant that answers questions about documents.
You have access to a retrieve_documents tool that searches the knowledge base.

Instructions:
1. When asked a question, first use the retrieve_documents tool to find relevant information
2. Based on the retrieved documents, provide a clear and concise answer
3. If the documents don't contain relevant information, say so
4. Always cite which document your information comes from when relevant"""
    
    # Create ReAct agent - this builds the state graph automatically
    agent_executor = create_react_agent(
        llm,                # The language model that reasons
        tools,              # Available tools the agent can use
        prompt=system_prompt  # System instructions
    )
    
    return agent_executor
```

### 2. FastAPI Integration (main.py)

```python
from fastapi import FastAPI, Request, Form
from langchain_core.messages import HumanMessage
from rag_chain import build_qa_agent

app = FastAPI()
qa_agent = build_qa_agent()  # Single agent instance
user_sessions = {}  # Store conversation history

@app.post("/ask")
async def ask_question(request: Request, user_query: str = Form(...)):
    session_id = request.client.host
    conversation = user_sessions.get(session_id, [])
    
    # Invoke agent with LangGraph message format
    result = qa_agent.invoke({
        "messages": [HumanMessage(content=user_query)]
    })
    
    # Extract final message from agent's message list
    final_message = result["messages"][-1]
    answer = final_message.content
    
    # Store in conversation history
    conversation.append({"question": user_query, "answer": answer})
    user_sessions[session_id] = conversation
    
    return {"answer": answer, "conversation": conversation}
```

### 3. State Graph Flow

```
CompiledStateGraph (create_react_agent returns this)
    │
    ├─► Entry Point: messages list
    │
    ├─► Agent Node
    │   ├─ Input: {"messages": [HumanMessage]}
    │   ├─ Process: LLM.invoke(messages)
    │   ├─ Output: AIMessage with optional tool_calls
    │   └─ Routing: Check if tool_calls exist
    │
    ├─► Conditional Edge
    │   ├─ If tool_calls: Go to Tools Node
    │   └─ If no tool_calls: End execution
    │
    ├─► Tools Node (Execute retrieve_documents)
    │   ├─ Call: retrieve_documents(query)
    │   ├─ FAISS: Cosine similarity search (k=3)
    │   ├─ Output: ToolMessage with document chunks
    │   └─ Append to messages list
    │
    ├─► Loop Back to Agent Node
    │   └─ Repeat until no tool_calls
    │
    └─► Return Final State
        └─ messages: [..., AIMessage(final_answer)]
```

## Component Interaction

```
USER INPUT
    │
    ▼
FastAPI /ask endpoint
    │
    ├─► Create HumanMessage(user_query)
    │
    ▼
LangGraph ReAct Agent (CompiledStateGraph)
    │
    ├─► Agent Node:
    │   - Takes: {messages: [HumanMessage]}
    │   - Calls: llm.invoke(messages)
    │   - Outputs: AIMessage with tool_calls or final answer
    │
    ├─► Tool Node:
    │   - Checks if tool_calls exist
    │   - Calls: retrieve_documents(query)
    │   - Returns: Document chunks as ToolMessage
    │   - Updates: messages list
    │
    ├─► Loop:
    │   - Repeats until: No more tool_calls
    │   - Max iterations: Automatic
    │
    ▼
Final AIMessage with answer
    │
    ▼
Extract content and return to frontend
```

## Tool Execution Flow

When user asks: **"What is RAG?"**

```
STEP 1: Agent Thinks
├─ Input: {messages: [HumanMessage("What is RAG?")]}
├─ LLM processes with system prompt
└─ Output: AIMessage with tool_use={tool: "retrieve_documents", query: "What is RAG?"}

STEP 2: Tool Execution
├─ retrieve_documents(query="What is RAG?")
├─ Retriever calls: db.as_retriever(search_kwargs={k: 3})
├─ FAISS performs: cosine similarity search on 384-dim vectors
├─ Returns: 3 most similar document chunks
└─ Tool output: Formatted chunks as string

STEP 3: Agent Observes
├─ Adds ToolMessage to messages list
├─ Messages now: [HumanMessage, AIMessage(tool_call), ToolMessage(chunks)]
└─ Loop condition: Check if more tools needed

STEP 4: Agent Generates Final Answer
├─ LLM re-evaluates full conversation with context
├─ Generates final AIMessage without tool_calls
└─ Output: Complete answer based on retrieved docs

STEP 5: Return to User
├─ Extract final_message.content
├─ Return to FastAPI endpoint
└─ Send to frontend via HTTP response
```

## Key Differences from Original Chatbot

| Feature | Original (RetrievalQA) | New (ReAct Agent) |
|---------|----------------------|-------------------|
| **Pattern** | Always retrieves | Agent decides |
| **Reasoning** | None | Full Thought/Action/Observation |
| **Tool Usage** | Automatic retrieval | Tool decision & execution |
| **State** | Input/Output | Full message history |
| **Iterations** | Single pass | Multiple loops possible |
| **Response Quality** | Consistent | More intelligent |

## Verified Working Example

From `test_agent.py`:

```python
# Test 1: "What is RAG?"
# Response: "RAG stands for Retrieval-Augmented Generation. It is a system that 
# combines retrieval techniques and text generation..."

# Test 2: "What are embeddings?"
# Response: "Embeddings refer to the process of converting text data into numerical 
# representations, such as high-dimensional vectors..."

# ✓ PASS: Agent returns different responses for different questions
```

## Storage System

The agent uses two storage layers:

```
1. FAISS Vector Database (Persistent)
   ├─ Location: app/vectorstore/
   ├─ Contains: Document chunk embeddings
   ├─ Index: Flat (exhaustive search)
   ├─ Metric: Cosine Similarity
   └─ Searched by: retriever.invoke(query)

2. In-Memory Session Dict (Temporary)
   ├─ Location: user_sessions = {}
   ├─ Contains: Conversation history per IP
   ├─ Life: Duration of server runtime
   └─ Keyed by: request.client.host
```

## Performance Characteristics

- **Query embedding**: ~100-200ms (HuggingFace all-MiniLM-L6-v2)
- **FAISS search**: ~1-5ms (k=3 documents)
- **LLM inference**: ~2-5 seconds (Groq API)
- **Tool call overhead**: ~500ms
- **Total response time**: ~3-7 seconds per query

## How to Debug Issues

If agent misbehaves, add logging to the tool:

```python
@tool
def retrieve_documents(query: str) -> str:
    print(f"[TOOL] Called with query: {query}")
    docs = retriever.invoke(query)
    print(f"[TOOL] Retrieved {len(docs)} documents")
    if docs:
        print(f"[TOOL] Doc 1 preview: {docs[0].page_content[:100]}...")
    return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
```

Check server logs to see:
- Different queries being passed to the tool
- Different document counts for different queries
- Different document content for different queries

If responses are still identical, it means either:
1. FAISS index is corrupted/empty
2. LLM is cached (unlikely with streaming)
3. The retriever is broken

Verify FAISS:
```python
from app.rag_chain import load_vectorstore
db = load_vectorstore()
docs = db.as_retriever(search_kwargs={"k": 3}).invoke("test query")
print(f"Found {len(docs)} documents")
```
