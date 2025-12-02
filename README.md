# RAG Assistant

A Retrieval-Augmented Generation (RAG) system built with LangChain, FAISS, and Groq LLM that answers questions based on PDF documents.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Workflow & Process Diagrams](#workflow--process-diagrams)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Components](#key-components)
- [API Endpoints](#api-endpoints)
- [Technologies](#technologies)

## 🎯 Overview

RAG Assistant is an intelligent question-answering system that:

1. **Ingests Documents**: Reads and processes PDF documents into semantic chunks
2. **Creates Embeddings**: Converts text chunks into vector embeddings using HuggingFace models
3. **Stores Vectors**: Maintains a FAISS vector database for efficient similarity search
4. **Retrieves Context**: Finds the most relevant document chunks for user queries
5. **Generates Answers**: Uses Groq's LLaMA-3.3-70B model to synthesize answers from retrieved context

The system is designed to provide accurate, context-aware responses by grounding answers in actual document content.

### Storage Systems (Two Different Types)

⚠️ **Important**: The system uses TWO separate storage mechanisms:

| Storage Type | Purpose | Location | Persistence |
|---|---|---|---|
| **FAISS Vector Store** | Document embeddings & chunks | `app/vectorstore/` | ✅ Persistent (disk) |
| **In-Memory Dictionary** | Conversation history (Q&A) | Python runtime | ❌ Temporary (RAM only) |

**FAISS Vectorstore** (`app/vectorstore/`):
- Stores all document embeddings (384-dimensional vectors)
- Stores original text chunks for retrieval
- Persisted to disk, survives server restart
- Used for semantic similarity search

**Session Dictionary** (in-memory):
- Stores conversation history per user
- Identified by client IP address
- Lost when server restarts
- Temporary - for UI chat display only

## 🏗️ System Architecture

### High-Level System Components Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          RAG ASSISTANT SYSTEM                                 │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                                │
│  ┌─────────────────────────────────┐         ┌──────────────────────────┐   │
│  │   USER INTERFACE LAYER          │         │  DATABASE LAYER          │   │
│  │  ┌───────────────────────────┐  │         │  ┌──────────────────────┐│   │
│  │  │  FastAPI Web Server       │  │         │  │  FAISS Vector Store   ││   │
│  │  │  - POST /ask              │  │         │  │  - 384-dim embeddings ││   │
│  │  │  - GET /                  │  │◄───────►│  │  - Cosine similarity  ││   │
│  │  │  - GET /reset             │  │         │  │  - Persistent storage ││   │
│  │  └───────────────────────────┘  │         │  └──────────────────────┘│   │
│  │         │                        │         │                          │   │
│  │         ▼                        │         │  ┌──────────────────────┐│   │
│  │  ┌───────────────────────────┐  │         │  │  Chunk Metadata      ││   │
│  │  │  HTML Templates    │  │         │  │  - Source references ││   │
│  │  │  - index.html             │  │         │  │  - Page numbers      ││   │
│  │  │                    │  │         │  │  - Document info     ││   │
│  │  └───────────────────────────┘  │         │  └──────────────────────┘│   │
│  └─────────────────────────────────┘         └──────────────────────────┘   │
│                                                                                │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    RAG CHAIN (CORE PROCESSING)                       │   │
│  │  ┌──────────────────────┐  ┌──────────────────┐  ┌──────────────┐  │   │
│  │  │  RETRIEVER COMPONENT │  │ PROMPT FORMATTER │  │  LLM MODULE  │  │   │
│  │  │  ┌────────────────┐  │  │  ┌────────────┐  │  │  ┌────────┐  │  │   │
│  │  │  │ Vector Search  │  │  │  │ Context    │  │  │  │ Groq   │  │  │   │
│  │  │  │ Encoder        │  │  │  │ Formatter  │  │  │  │ LLaMA  │  │  │   │
│  │  │  │ (HuggingFace)  │  │  │  │            │  │  │  │ 3.3-70B│  │  │   │
│  │  │  │                │  │  │  │ Question   │  │  │  │        │  │  │   │
│  │  │  │ Search: k=3    │  │  │  │ Injection  │  │  │  │ Temp:  │  │  │   │
│  │  │  │ Default metric*│  │  │  │            │  │  │  │ 0.2    │  │  │   │
│  │  │  │                │  │  │  │ Custom     │  │  │  │        │  │  │   │
│  │  │  │                │  │  │  │ Instructions│ │  │  │ API:   │  │  │   │
│  │  │  └────────────────┘  │  │  │            │  │  │  │ Groq   │  │  │   │
│  │  └──────────────────────┘  │  └────────────┘  │  │  └────────┘  │  │   │
│  │           ▲                │        ▲          │  │      ▲       │  │   │
│  │           │                │        │          │  │      │       │  │   │
│  │           └────────────────┴────────┴──────────┴──┴──────┘       │  │   │
│  │                                                                    │  │   │
│  └────────────────────────────────────────────────────────────────────┘  │
│                           │                                                │
│                           ▼                                                │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │            DOCUMENT INGESTION PIPELINE (Offline)                │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │   │
│  │  │ PDF Reader   │  │ Text Splitter│  │ Embedding Generator  │  │   │
│  │  │ (PyPDF2)     │  │ (1000 tokens)│  │ (HuggingFace Model)  │  │   │
│  │  │              │  │ Overlap: 100 │  │ Model: all-MiniLM-   │  │   │
│  │  │ Input:       │  │              │  │ L6-v2 (384-dim)      │  │   │
│  │  │ about_rag.   │  │ Output:      │  │                      │  │   │
│  │  │ pdf          │  │ Text chunks  │  │ Output: Vectors      │  │   │
│  │  └──────┬───────┘  └──────┬───────┘  └─────────┬────────────┘  │   │
│  │         └──────────────────┴──────────────────────┘              │   │
│  │                            │                                     │   │
│  │                            ▼                                     │   │
│  │                  ┌──────────────────────┐                       │   │
│  │                  │ FAISS Index Storage  │                       │   │
│  │                  │ (vectorstore/)       │                       │   │
│  │                  └──────────────────────┘                       │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                                                                                │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Component Interaction Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                           │
│  User Browser Request                                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  POST /ask?user_query="What is RAG?"                             │   │
│  └──────────────────────────┬──────────────────────────────────────┘   │
│                             │                                            │
│                             ▼                                            │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ FastAPI Endpoint Handler                                        │   │
│  │ - Extract user_query from form                                 │   │
│  │ - Get/Create session for user                                  │   │
│  │ - Call RAG Chain Invoke                                        │   │
│  └──────────────────────────┬──────────────────────────────────────┘   │
│                             │                                            │
│                             ▼                                            │
│  ┌──────────────────────────────────────────────────────────────┐      │
│  │ LANGCHAIN EXECUTION                                           │      │
│  │ ┌────────────────────────────────────────────────────────┐  │      │
│  │ │ Step 1: RetrievalQA Chain Invocation                  │  │      │
│  │ │ - Input: {"query": "What is RAG?"}                    │  │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  │              │                                               │      │
│  │ ┌────────────▼───────────────────────────────────────────┐  │      │
│  │ │ Step 2: Query Embedding Generation                    │  │      │
│  │ │ - Use HuggingFace Encoder                              │  │      │
│  │ │ - Convert "What is RAG?" → 384-dim vector             │  │      │
│  │ │ - Output: [0.234, -0.567, 0.891, ..., 0.123]         │  │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  │              │                                               │      │
│  │ ┌────────────▼───────────────────────────────────────────┐  │      │
│  │ │ Step 3: FAISS Similarity Search                       │  │      │
│  │ │ - Query: [0.234, -0.567, 0.891, ..., 0.123]          │  │      │
│  │ │ - Search: k=3 (returns top-3 similar chunks)          │  │      │
│  │ │ - Metric: Cosine Similarity (FAISS default)           │  │      │
│  │ │                                                         │  │      │
│  │ │ Results:                                               │  │      │
│  │ │ [1] "RAG is a technique combining retrieval..." (0.94)│  │      │
│  │ │ [2] "Vector databases enable semantic search..." (0.87)│ │      │
│  │ │ [3] "Embeddings map text to high-dim spaces..." (0.81)│ │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  │              │                                               │      │
│  │ ┌────────────▼───────────────────────────────────────────┐  │      │
│  │ │ Step 4: Context Assembly                              │  │      │
│  │ │ - Format retrieved chunks as context                  │  │      │
│  │ │ - Build prompt template                               │  │      │
│  │ │                                                         │  │      │
│  │ │ Formatted Prompt:                                      │  │      │
│  │ │ ─────────────────────────────────────────────────      │  │      │
│  │ │ Use the following pieces of context to answer the     │  │      │
│  │ │ question concisely and clearly.                       │  │      │
│  │ │                                                         │  │      │
│  │ │ Context:                                               │  │      │
│  │ │ RAG is a technique combining retrieval...              │  │      │
│  │ │ Vector databases enable semantic search...             │  │      │
│  │ │ Embeddings map text to high-dim spaces...             │  │      │
│  │ │                                                         │  │      │
│  │ │ Question: What is RAG?                                 │  │      │
│  │ │                                                         │  │      │
│  │ │ Answer: ___________                                    │  │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  │              │                                               │      │
│  │ ┌────────────▼───────────────────────────────────────────┐  │      │
│  │ │ Step 5: LLM API Call (Groq)                           │  │      │
│  │ │ - Model: llama-3.3-70b-versatile                      │  │      │
│  │ │ - Temperature: 0.2 (deterministic, factual)           │  │      │
│  │ │ - Max tokens: unlimited                               │  │      │
│  │ │ - Timeout: standard                                   │  │      │
│  │ │                                                         │  │      │
│  │ │ Groq Response:                                         │  │      │
│  │ │ "RAG (Retrieval-Augmented Generation) combines        │  │      │
│  │ │  information retrieval with generative language       │  │      │
│  │ │  models. It retrieves relevant documents from a       │  │      │
│  │ │  knowledge base and uses them as context to           │  │      │
│  │ │  generate accurate, grounded responses."             │  │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  │              │                                               │      │
│  │ ┌────────────▼───────────────────────────────────────────┐  │      │
│  │ │ Step 6: Response Processing                           │  │      │
│  │ │ - Extract answer from LLM output                       │  │      │
│  │ │ - Include source_documents metadata                    │  │      │
│  │ │ - Format for HTTP response                            │  │      │
│  │ │                                                         │  │      │
│  │ │ Output: {                                              │  │      │
│  │ │   "result": "RAG (Retrieval-Augmented...",            │  │      │
│  │ │   "source_documents": [                                │  │      │
│  │ │     {"page_content": "RAG is...", "metadata": {...}}, │  │      │
│  │ │     {...}, {...}                                      │  │      │
│  │ │   ]                                                    │  │      │
│  │ │ }                                                       │  │      │
│  │ └────────────┬───────────────────────────────────────────┘  │      │
│  └──────────────┼──────────────────────────────────────────────┘      │
│                 │                                                       │
│                 ▼                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ Response Rendering                                              │  │
│  │ - Store Q&A in user session                                    │  │
│  │ - Render HTML template with updated conversation              │  │
│  │ - Include citation links to source documents                  │  │
│  └──────────────────────────────────────────────────────────────────┘  │
│                 │                                                       │
│                 ▼                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │ Browser Display                                                 │  │
│  │ Shows: Question + Answer + Source Citations                    │  │
│  └─────────────────────────────────────────────────────────────────┘  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## 📊 Architecture: LangChain + LangGraph Integration

### Framework Usage

The RAG system uses **both LangChain and LangGraph** for complementary purposes:

- **LangChain**: Manages vectorstore (FAISS), embeddings, LLM (ChatGroq), and tool definition
- **LangGraph**: Orchestrates the ReAct agent that coordinates retrieval and generation

### Agent Components Deep Dive

#### **1. LangGraph ReAct Agent** (Orchestrator)
```
┌─────────────────────────────────────────────────────────────┐
│                   RETRIEVALQA CHAIN                          │
│                 (Chain Orchestrator)                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Purpose: Coordinate retrieval and generation steps         │
│                                                               │
│  Configuration:                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ chain_type = "stuff"                                │   │
│  │ - Concatenates all retrieved docs into one prompt   │   │
│  │ - Suitable for contexts < 8k tokens                 │   │
│  │ - Simple but effective for small doc retrieval      │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ return_source_documents = True                      │   │
│  │ - Returns original document chunks with responses   │   │
│  │ - Enables citation and traceability                 │   │
│  │ - Critical for production RAG systems               │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  Input Flow:  user_query → [Retriever] → [LLM] → Output   │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

#### **2. Retriever Component** (Document Search Engine)
```
┌─────────────────────────────────────────────────────────────┐
│                   RETRIEVER COMPONENT                        │
│              (Semantic Search Engine)                        │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Input: User Question                                       │
│  ─────────────────────────────────────────────────────      │
│  "What is Retrieval-Augmented Generation?"                  │
│           │                                                  │
│           ▼                                                  │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ EMBEDDING ENCODER                                   │   │
│  │ ┌──────────────────────────────────────────────┐   │   │
│  │ │ Model: sentence-transformers/all-MiniLM-L6-v2   │   │
│  │ │ - 384-dimensional vectors                       │   │
│  │ │ - HuggingFace Transformers                       │   │
│  │ │ - CPU/GPU efficient                              │   │
│  │ │ - Semantic understanding of text                 │   │
│  │ │                                                  │   │
│  │ │ Process:                                         │   │
│  │ │ 1. Tokenize input text                           │   │
│  │ │ 2. Pass through transformer layers               │   │
│  │ │ 3. Mean pooling of token embeddings              │   │
│  │ │ 4. Normalize to unit vector                      │   │
│  │ └──────────────────────────────────────────────┘   │   │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│  Output: Query Vector [0.234, -0.567, 0.891, ...]        │
│  (384 dimensions)                                         │
│           │                                                │
│           ▼                                                │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ FAISS VECTOR DATABASE                              │  │
│  │ ┌─────────────────────────────────────────────────┐│  │
│  │ │ Index Type: Flat (Exhaustive Search)            ││  │
│  │ │ Metric: Cosine Similarity (FAISS default)       ││  │
│  │ │ Scale: 384-dimensional space                    ││  │
│  │ │                                                  ││  │
│  │ │ Contains:                                        ││  │
│  │ │ - All document chunk embeddings                 ││  │
│  │ │ - Original text content                         ││  │
│  │ │ - Metadata (source, page, position)             ││  │
│  │ │                                                  ││  │
│  │ │ Search Operation (implicit):                    ││  │
│  │ │ 1. Compute cosine similarity (default metric)   ││  │
│  │ │ 2. Find top-k (k=3) most similar chunks         ││  │
│  │ │ 3. Return with similarity scores                ││  │
│  │ └─────────────────────────────────────────────────┘│  │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│  Output: Top-3 Most Relevant Chunks                       │
│  ─────────────────────────────────────────────────────    │
│  [1] Score: 0.942                                         │
│      "RAG combines retrieval with generation to provide   │
│      factual, grounded answers..."                        │
│                                                            │
│  [2] Score: 0.876                                         │
│      "Vector databases enable efficient semantic          │
│      search by storing embeddings..."                     │
│                                                            │
│  [3] Score: 0.814                                         │
│      "Embeddings map natural language to continuous      │
│      vector spaces..."                                    │
│                                                            │
└─────────────────────────────────────────────────────────┘
```

#### **3. PromptTemplate Component** (Instruction Designer)
```
┌─────────────────────────────────────────────────────────────┐
│                   PROMPT TEMPLATE                            │
│            (Instruction & Context Formatter)                 │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Template Variables: {context}, {question}                  │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ TEMPLATE STRING:                                    │   │
│  │ ─────────────────────────────────────────────────   │   │
│  │ Use the following pieces of context to answer      │   │
│  │ the question concisely and clearly. Keep your      │   │
│  │ answer brief and to the point. Avoid verbose       │   │
│  │ explanations or unnecessary formatting.            │   │
│  │                                                     │   │
│  │ Context:                                            │   │
│  │ {context}                                           │   │
│  │                                                     │   │
│  │ Question: {question}                                │   │
│  │                                                     │   │
│  │ Answer:                                             │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  Input Variables:                                           │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ context = Retrieved document chunks (3 chunks)      │  │
│  │ question = User's original question                 │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  Key Design Choices:                                        │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ ✓ Concise instruction: Prevents verbose responses   │  │
│  │ ✓ Context-first: Provides grounding data            │  │
│  │ ✓ Clear separator: Distinguishes sections           │  │
│  │ ✓ Simple format: Works with any LLM                 │  │
│  │ ✓ Factuality focus: Discourages hallucination       │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  Output: Formatted Prompt for LLM                          │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

#### **4. ChatGroq Component** (LLM Interface)
```
┌─────────────────────────────────────────────────────────────┐
│                    CHATGROQ LLM MODULE                       │
│              (Language Model Interface)                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  LLM Provider: Groq (Fast AI Inference)                     │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ MODEL: llama-3.3-70b-versatile                      │   │
│  │ ────────────────────────────────────────────────    │   │
│  │ • Parameters: 70 billion                             │   │
│  │ • Architecture: Transformer-based LLaMA              │   │
│  │ • Training: Aligned for instruction following        │   │
│  │ • Context window: 8K tokens                          │   │
│  │ • Inference: Groq tensor processing unit (TPU)       │   │
│  │ • Latency: < 100ms per token (fast)                  │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ CONFIGURATION PARAMETERS:                           │   │
│  │ ────────────────────────────────────────────────    │   │
│  │ groq_api_key = "gsk_*"                              │   │
│  │   Authentication for Groq API access                │   │
│  │                                                     │   │
│  │ temperature = 0.2                                   │   │
│  │   • Low temperature → Deterministic, factual       │   │
│  │   • Reduces randomness & hallucination              │   │
│  │   • Range: 0 (deterministic) to 1 (creative)       │   │
│  │                                                     │   │
│  │ model_name = "llama-3.3-70b-versatile"             │   │
│  │   Specifies which version of LLaMA to use           │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ API INTERACTION:                                    │   │
│  │ ────────────────────────────────────────────────    │   │
│  │                                                     │   │
│  │ Request:                                            │   │
│  │ ┌──────────────────────────────────────────────┐   │   │
│  │ │ POST https://api.groq.com/openai/v1/chat... │   │   │
│  │ │ Headers: Authorization: Bearer {token}      │   │   │
│  │ │ Body: {                                      │   │   │
│  │ │   "model": "llama-3.3-70b-versatile",      │   │   │
│  │ │   "messages": [                              │   │   │
│  │ │     {"role": "user", "content": prompt}     │   │   │
│  │ │   ],                                         │   │   │
│  │ │   "temperature": 0.2,                        │   │   │
│  │ │   "max_tokens": null                         │   │   │
│  │ │ }                                            │   │   │
│  │ └──────────────────────────────────────────────┘   │   │
│  │                                                     │   │
│  │ Response:                                           │   │
│  │ ┌──────────────────────────────────────────────┐   │   │
│  │ │ {                                            │   │   │
│  │ │   "choices": [{                               │   │   │
│  │ │     "message": {                              │   │   │
│  │ │       "role": "assistant",                    │   │   │
│  │ │       "content": "RAG is a technique that..." │   │   │
│  │ │     }                                         │   │   │
│  │ │   }],                                         │   │   │
│  │ │   "usage": {                                  │   │   │
│  │ │     "prompt_tokens": 245,                     │   │   │
│  │ │     "completion_tokens": 156                 │   │   │
│  │ │   }                                           │   │   │
│  │ │ }                                             │   │   │
│  │ └──────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  Output: Generated Answer                                   │
│  ─────────────────────────────────────────────────────      │
│  "Retrieval-Augmented Generation (RAG) is a technique      │
│   that combines information retrieval with generative       │
│   language models. It retrieves relevant documents from     │
│   a knowledge base and uses them as context to generate     │
│   accurate, grounded responses..."                          │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### Complete LangChain Execution Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LANGCHAIN PIPELINE EXECUTION                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  Stage 1: INITIALIZATION (build_qa_chain)                                   │
│  ──────────────────────────────────────────────────────────────────────────  │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ Step A: Load FAISS Vector Store                                        │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ embeddings = HuggingFaceEmbeddings(                             │ │ │
│  │ │     model_name="sentence-transformers/all-MiniLM-L6-v2"        │ │ │
│  │ │ )                                                               │ │ │
│  │ │ db = FAISS.load_local("vectorstore/", embeddings)             │ │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  │ Output: FAISS vector database instance                               │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ Step B: Create Retriever from FAISS                                    │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ retriever = db.as_retriever(                                     │ │ │
│  │ │     search_kwargs={"k": 3}  # Return top-3 chunks               │ │ │
│  │ │ )                                                               │ │ │
│  │ │ Note: Uses FAISS default metric (cosine similarity)              │ │ │
│  │ │ Output: Retriever callable that searches FAISS                       │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ Step C: Initialize Groq LLM                                           │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ llm = ChatGroq(                                                  │ │ │
│  │ │     groq_api_key="gsk_...",                                      │ │ │
│  │ │     model_name="llama-3.3-70b-versatile",                        │ │ │
│  │ │     temperature=0.2                                              │ │ │
│  │ │ )                                                               │ │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  │ Output: ChatGroq instance ready for API calls                        │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ Step D: Define Custom Prompt Template                                 │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ prompt = PromptTemplate(                                         │ │ │
│  │ │     template=CUSTOM_PROMPT_TEMPLATE,                            │ │ │
│  │ │     input_variables=["context", "question"]                     │ │ │
│  │ │ )                                                               │ │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  │ Output: Callable template for formatting prompts                    │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ Step E: Assemble RetrievalQA Chain                                    │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ qa_chain = RetrievalQA.from_chain_type(                         │ │ │
│  │ │     llm=llm,                                                     │ │ │
│  │ │     chain_type="stuff",                                          │ │ │
│  │ │     retriever=retriever,                                         │ │ │
│  │ │     return_source_documents=True,                                │ │ │
│  │ │     chain_type_kwargs={"prompt": prompt}                        │ │ │
│  │ │ )                                                               │ │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  │ Output: Fully configured RAG chain                                  │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                               │
│  ║════════════════════════════════════════════════════════════════════════ ║ │
│  ║  RAG Chain Ready for Inference                                         ║ │
│  ║════════════════════════════════════════════════════════════════════════ ║ │
│                                                                               │
│  Stage 2: INFERENCE (qa_chain.invoke)                                       │
│  ──────────────────────────────────────────────────────────────────────────  │
│                                                                               │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ User Query Input                                                       │ │
│  │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│  │ │ qa_chain.invoke("What is RAG?")                                  │ │ │
│  │ │ → Internally converts to: {"query": "What is RAG?"}             │ │ │
│  │ └──────────────────────────────────────────────────────────────────┘ │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│           │                                                                   │
│           ▼                                                                   │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ PHASE 1: RETRIEVAL                                                    │ │
│  │ retriever.__call__("What is RAG?")                                    │ │
│  │                                                                        │ │
│  │ (a) Encode question → 384-dim vector                                  │ │
│  │ (b) Search FAISS index with k=3                                       │ │
│  │ (c) Return top-3 document chunks with scores                          │ │
│  │                                                                        │ │
│  │ Returns: List[Document]                                               │ │
│  │ [                                                                     │ │
│  │   Document(page_content="RAG combines retrieval...", metadata={...}), │ │
│  │   Document(page_content="Vector databases enable...", metadata={...}),│ │
│  │   Document(page_content="Embeddings map text...", metadata={...})    │ │
│  │ ]                                                                     │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│           │                                                                   │
│           ▼                                                                   │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ PHASE 2: PROMPT FORMATTING                                            │ │
│  │                                                                        │ │
│  │ (a) Format retrieved docs into context string                        │ │
│  │ (b) Render prompt template with:                                    │ │
│  │     - context = concatenated document chunks                         │ │
│  │     - question = "What is RAG?"                                     │ │
│  │                                                                        │ │
│  │ Output Prompt:                                                        │ │
│  │ ────────────────────────────────────────────────────────────────      │ │
│  │ Use the following pieces of context to answer the question concisely │ │
│  │ and clearly. Keep your answer brief and to the point. Avoid verbose  │ │
│  │ explanations or unnecessary formatting.                              │ │
│  │                                                                        │ │
│  │ Context:                                                              │ │
│  │ RAG combines retrieval with generation to provide factual,           │ │
│  │ grounded answers...                                                   │ │
│  │                                                                        │ │
│  │ Vector databases enable efficient semantic search by storing         │ │
│  │ embeddings...                                                         │ │
│  │                                                                        │ │
│  │ Embeddings map natural language to continuous vector spaces...      │ │
│  │                                                                        │ │
│  │ Question: What is RAG?                                               │ │
│  │                                                                        │ │
│  │ Answer:                                                               │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│           │                                                                   │
│           ▼                                                                   │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ PHASE 3: LLM GENERATION                                               │ │
│  │ llm(prompt_string, temperature=0.2)                                   │ │
│  │                                                                        │ │
│  │ (a) Send formatted prompt to Groq API                                │ │
│  │ (b) LLaMA-3.3-70B processes with low temperature (factual mode)      │ │
│  │ (c) Generate response token-by-token                                  │ │
│  │ (d) Return complete response text                                     │ │
│  │                                                                        │ │
│  │ Output:                                                                │ │
│  │ "Retrieval-Augmented Generation (RAG) is a technique that combines    │ │
│  │  information retrieval with generative language models. It retrieves  │ │
│  │  relevant documents from a knowledge base and uses them as context    │ │
│  │  to generate accurate, grounded responses..."                         │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│           │                                                                   │
│           ▼                                                                   │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ PHASE 4: RESPONSE ASSEMBLY                                            │ │
│  │                                                                        │ │
│  │ Chain returns:                                                        │ │
│  │ {                                                                     │ │
│  │   "query": "What is RAG?",                                            │ │
│  │   "result": "Retrieval-Augmented Generation (RAG) is...",            │ │
│  │   "source_documents": [                                               │ │
│  │     {page_content: "RAG combines...", metadata: {...}},              │ │
│  │     {page_content: "Vector databases...", metadata: {...}},          │ │
│  │     {page_content: "Embeddings map...", metadata: {...}}             │ │
│  │   ]                                                                   │ │
│  │ }                                                                     │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│           │                                                                   │
│           ▼                                                                   │
│  Final Output Available for Web UI / CLI                                     │
│                                                                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 💾 System Components Explained

### Document Ingestion Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│          DOCUMENT INGESTION & VECTORIZATION                 │
│             (One-time Setup Process)                        │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ STEP 1: PDF READING                                │   │
│  │ ─────────────────────────────────────────────────  │   │
│  │ File: app/data/about_rag.pdf                       │   │
│  │ Tool: PyPDF2.PdfReader                             │   │
│  │                                                    │   │
│  │ Process:                                           │   │
│  │ 1. Open PDF file from disk                         │   │
│  │ 2. Iterate through all pages                       │   │
│  │ 3. Extract text from each page                     │   │
│  │ 4. Concatenate into single document string         │   │
│  │                                                    │   │
│  │ Output: Raw text string (full PDF content)         │   │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ STEP 2: TEXT CHUNKING                              │   │
│  │ ─────────────────────────────────────────────────  │   │
│  │ Tool: CharacterTextSplitter (LangChain)             │   │
│  │                                                    │   │
│  │ Parameters:                                        │   │
│  │ • chunk_size = 1000                                │   │
│  │   → Each chunk is ~1000 tokens (≈ 750-800 words) │   │
│  │ • chunk_overlap = 100                              │   │
│  │   → 100 token overlap between adjacent chunks     │   │
│  │   → Prevents context loss at chunk boundaries      │   │
│  │ • separator = "\n"                                 │   │
│  │   → Split by newlines to preserve document flow   │   │
│  │                                                    │   │
│  │ Rationale:                                         │   │
│  │ ✓ 1000 tokens: Optimal for semantic search        │   │
│  │ ✓ Overlap: Ensures context continuity             │   │
│  │ ✓ Newline separator: Respects document structure  │   │
│  │                                                    │   │
│  │ Output: List of text chunks (array of strings)    │   │
│  │ Example: ["RAG is a technique...", "Vector...", ...]│  │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ STEP 3: EMBEDDING GENERATION                       │   │
│  │ ─────────────────────────────────────────────────  │   │
│  │ Tool: HuggingFaceEmbeddings                         │   │
│  │ Model: sentence-transformers/all-MiniLM-L6-v2     │   │
│  │                                                    │   │
│  │ Model Details:                                     │   │
│  │ • Type: Sentence Transformer                       │   │
│  │ • Output: 384-dimensional vectors                  │   │
│  │ • Training: Semantic similarity (STSB dataset)    │   │
│  │ • Speed: ~1000 sentences/sec on CPU                │   │
│  │ • Size: ~90MB (small, CPU-friendly)                │   │
│  │                                                    │   │
│  │ For Each Chunk:                                    │   │
│  │ 1. Tokenize text                                   │   │
│  │ 2. Pass through transformer encoder                │   │
│  │ 3. Pool token embeddings (mean pooling)            │   │
│  │ 4. Normalize to unit vector                        │   │
│  │ 5. Output: 384-dimensional embedding vector        │   │
│  │                                                    │   │
│  │ Output: List of embeddings                         │   │
│  │ Example: [[0.234, -0.567, ..., 0.891],            │   │
│  │           [0.112, 0.456, ..., -0.234], ...]       │   │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ STEP 4: FAISS VECTOR INDEX CREATION                │   │
│  │ ─────────────────────────────────────────────────  │   │
│  │ Tool: FAISS (Facebook AI Similarity Search)         │   │
│  │ Type: Flat index (exhaustive search)                │   │
│  │                                                    │   │
│  │ Process:                                           │   │
│  │ 1. Create index structure                          │   │
│  │ 2. Add embeddings from all chunks                  │   │
│  │ 3. Store original text (page_content)              │   │
│  │ 4. Store metadata (source, page #, etc.)           │   │
│  │                                                    │   │
│  │ Index Contents:                                    │   │
│  │ ┌──────────────────────────────────────────────┐  │   │
│  │ │ FAISS Index (app/vectorstore/index.faiss)   │  │   │
│  │ │                                              │  │   │
│  │ │ n_embeddings: 50 (50 chunks)                 │  │   │
│  │ │ embedding_dim: 384                           │  │   │
│  │ │ distance_metric: cosine                      │  │   │
│  │ │                                              │  │   │
│  │ │ Chunk 1: vector=[...], text="RAG is..."     │  │   │
│  │ │ Chunk 2: vector=[...], text="Vector db..."  │  │   │
│  │ │ Chunk 3: vector=[...], text="Embeddings..." │  │   │
│  │ │ ...                                          │  │   │
│  │ │ Chunk n: vector=[...], text="..."            │  │   │
│  │ └──────────────────────────────────────────────┘  │   │
│  │                                                    │   │
│  │ Output: FAISS index saved to disk                 │   │
│  │ Files: index.faiss, index.pkl (metadata)          │   │
│  └────────────────┬──────────────────────────────────┘   │
│                   │                                        │
│                   ▼                                        │
│         INGESTION COMPLETE                                │
│  Ready for Retrieval in Production                        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### Web Server Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              FASTAPI WEB SERVER                              │
│           (Main Application Entry Point)                     │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Framework: FastAPI (Modern async web framework)            │
│  ASGI Server: Uvicorn (High-performance)                     │
│  Port: 8000                                                  │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ ROUTE: GET /                                        │  │
│  │ ─────────────────────────────────────────────────── │  │
│  │ Purpose: Load chat interface                        │  │
│  │                                                     │  │
│  │ Process:                                            │  │
│  │ 1. Extract session ID from request.client.host      │  │
│  │ 2. Retrieve user session from user_sessions dict   │  │
│  │    Default: empty list if new session               │  │
│  │ 3. Load templates from app/templates/               │  │
│  │ 4. Render index.html with conversation history     │  │
│  │                                                     │  │
│  │ Response: HTML page with chat interface             │  │
│  │                                                     │  │
│  │ Code:                                               │  │
│  │ @app.get("/", response_class=HTMLResponse)         │  │
│  │ async def home(request: Request):                   │  │
│  │     session_id = request.client.host                │  │
│  │     conversation = user_sessions.get(session_id, [])│  │
│  │     return templates.TemplateResponse(...)          │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ ROUTE: POST /ask                                    │  │
│  │ ─────────────────────────────────────────────────── │  │
│  │ Purpose: Process user questions and generate answers  │  │
│  │                                                     │  │
│  │ Input Parameters:                                   │  │
│  │ • user_query: str (form field)                      │  │
│  │   → User's natural language question                │  │
│  │                                                     │  │
│  │ Process:                                            │  │
│  │ 1. Get session_id = request.client.host              │  │
│  │ 2. Load existing conversation from session          │  │
│  │ 3. Invoke qa_chain with user_query                  │  │
│  │    → Triggers full LangChain pipeline                │  │
│  │ 4. Extract answer from result["result"]             │  │
│  │ 5. Append {"question": query, "answer": answer}    │  │
│  │    to conversation list                             │  │
│  │ 6. Store updated conversation in user_sessions     │  │
│  │ 7. Re-render HTML with updated conversation        │  │
│  │                                                     │  │
│  │ Response: Updated HTML page with new Q&A           │  │
│  │                                                     │  │
│  │ Code:                                               │  │
│  │ @app.post("/ask", response_class=HTMLResponse)     │  │
│  │ async def ask_question(request: Request,           │  │
│  │                         user_query: str = Form(...)): │  │
│  │     result = qa_chain.invoke(user_query)            │  │
│  │     answer = result["result"]                       │  │
│  │     # Store and re-render...                        │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ ROUTE: GET /reset                                   │  │
│  │ ─────────────────────────────────────────────────── │  │
│  │ Purpose: Clear conversation history                 │  │
│  │                                                     │  │
│  │ Process:                                            │  │
│  │ 1. Get session_id from request                      │  │
│  │ 2. Clear user_sessions[session_id] = []             │  │
│  │ 3. Redirect to "/" with status 302                  │  │
│  │                                                     │  │
│  │ Response: Redirect to home page                     │  │
│  │                                                     │  │
│  │ Code:                                               │  │
│  │ @app.get("/reset")                                  │  │
│  │ async def reset(request: Request):                  │  │
│  │     user_sessions[session_id] = []                  │  │
│  │     return RedirectResponse("/", status_code=302)   │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  Session Management:                                        │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ Storage: In-memory dictionary (Python dict)          │  │
│  │ Key: IP address (request.client.host)               │  │
│  │ Value: List of Q&A pairs per session                │  │
│  │                                                     │  │
│  │ Example:                                            │  │
│  │ user_sessions = {                                   │  │
│  │   "192.168.1.100": [                                │  │
│  │     {"question": "What is RAG?",                    │  │
│  │      "answer": "RAG is..."},                        │  │
│  │     {"question": "How does embedding work?",        │  │
│  │      "answer": "Embeddings are..."}                 │  │
│  │   ],                                                │  │
│  │   "192.168.1.101": [...]                            │  │
│  │ }                                                   │  │
│  │                                                     │  │
│  │ NOTE: Memory is lost on server restart              │  │
│  │ For production: Use database (Redis, PostgreSQL)    │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
│  Template Rendering:                                        │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ Engine: Jinja2 (Python template language)            │  │
│  │ Template: app/templates/index.html                   │  │
│  │                                                     │  │
│  │ Variables passed to template:                       │  │
│  │ • request: FastAPI request object                   │  │
│  │ • conversation: List of Q&A pairs                   │  │
│  │                                                     │  │
│  │ Template renders:                                   │  │
│  │ ✓ Chat message history                              │  │
│  │ ✓ Input form for new question                       │  │
│  │ ✓ Inline CSS styling                                │  │
│  │ ✓ Reset button                                      │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## 📦 Installation

### Prerequisites

- Python 3.10+
- pip or conda
- Docker

### Local Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd rag_assistant
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

### Docker Installation

1. **Build the Docker image**:
   ```bash
   docker build -t rag-assistant .
   ```

2. **Run the container**:
   ```bash
   docker run -p 8000:8000 -e GROQ_API_KEY=your_key rag-assistant
   ```

## ⚙️ Configuration

### Environment Variables

```env
GROQ_API_KEY        # Required: Groq API key for LLaMA model access
```

### Key Configuration Files

**`app/config.py`**
- API keys and credentials
- Model configuration

**`requirements.txt`**
- All Python dependencies
- LangChain, FastAPI, FAISS, etc.

## 🚀 Usage

### 1. Ingest a PDF Document

```bash
python -m app.ingestion
```

This will:
- Read `app/data/about_rag.pdf`
- Split into chunks (1000 tokens, 100 overlap)
- Generate embeddings using HuggingFace
- Create/update FAISS vector store in `app/vectorstore/`

### 2. Interactive CLI Mode

```bash
python -m app.rag_chain
```

Interact with the RAG system from command line:
```
Ask a question about your PDF (type 'exit' to quit):
Q: What is RAG?
Answer: [LLM response with source chunks]
```

### 3. Web Interface

**Start the FastAPI server**:
```bash
uvicorn app.main:app --reload
```

**Access the web UI**:
- Open browser to `http://localhost:8000`
- Type questions and get real-time answers
- Conversation history is maintained per session

## 📁 Project Structure

```
rag_assistant/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container configuration
├── hello.py                     # Simple test script
│
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI web server
│   ├── config.py               # Configuration & secrets
│   ├── rag_chain.py            # LangChainRAGimplementation
│   ├── ingestion.py            # PDF processing pipeline
│   ├── retrieval.py            # Retrieval utilities
│   │
│   ├── data/
│   │   └── about_rag.pdf       # Sample PDF document
│   │
│   ├── vectorstore/
│   │   └── index.faiss         # FAISS vector database
│   │
│   └── templates/
│       └── index.html          # Web UI template
│
├── rag_agent/                  # (Future: Agent-based RAG)
│
└── __pycache__/               # Python cache
```

## 🔧 Key Components

### 1. **main.py** - FastAPI Web Server
- Handles HTTP requests for web UI
- Manages user sessions (per IP address)
- Routes: `/` (GET), `/ask` (POST), `/reset` (GET)
- **Creates fresh agent instance for each request** to avoid state persistence
- Integrates RAG agent for answering questions

### 2. **rag_chain.py** - LangChain + LangGraph RAG Agent
- `load_vectorstore()` - Load FAISS database with HuggingFace embeddings (LangChain)
- `build_qa_agent()` - Create LangGraph ReAct agent with LangChain retrieval tool
- `interactive_qa()` - CLI interface for testing
- Fresh agent instance per request (stateless, no state persistence)
- Tool: retrieve_documents (LangChain @tool, used by LangGraph agent)

### 3. **ingestion.py** - Document Processing Pipeline
- `read_pdf()` - Extract text from PDF pages
- `chunk_text_with_splitter()` - Split into semantic chunks
- `ingest_pdf()` - Full pipeline: read → chunk → embed → store
- Outputs FAISS vector store for retrieval

### 4. **config.py** - Configuration Management
- Stores Groq API key
- Centralized configuration source

## 🔌 API Endpoints

### GET `/`
Load the main chat interface
- **Response**: HTML page with conversation history

### POST `/ask`
Submit a question and get an answer
- **Parameters**:
  - `user_query` (Form): The question to ask
- **Response**: HTML with updated conversation history

### GET `/reset`
Clear conversation history for current session
- **Response**: Redirect to homepage

## 🛠️ Technologies

### Core Frameworks
- **FastAPI** - Modern web framework for building APIs
- **LangChain** - Framework for LLM applications (vectorstores, embeddings, tools)
  - FAISS vectorstore for semantic search
  - HuggingFaceEmbeddings for text encoding
  - ChatGroq for LLM interface
  - @tool decorator for defining retrieval tool
- **LangGraph** - Framework for agentic applications
  - create_react_agent for managing reasoning + action loop
  - Message-based state management and tool calling

### Language Models & Embeddings
- **Groq LLaMA-3.3-70B** - Fast inference LLM via Groq API
- **HuggingFace Embeddings** - sentence-transformers/all-MiniLM-L6-v2
  - 384-dimensional embeddings
  - Fast CPU inference

### Vector Database
- **FAISS** - Facebook AI Similarity Search (Persistent - Disk Storage)
  - Stores document embeddings
  - File location: `app/vectorstore/`
  - Files: `index.faiss`, `index.pkl`

### Session Management (Conversation History)
- **In-memory Python Dictionary** - Session-based conversation history
  - Stores Q&A pairs per user session
  - Key: Client IP address
  - Lost on server restart (temporary storage only)

### Data Processing
- **PyPDF2** - PDF text extraction
- **CharacterTextSplitter** - Intelligent text chunking
- **Pydantic** - Data validation

### Deployment
- **Docker** - Container orchestration
- **Uvicorn** - ASGI server for FastAPI
- **Jinja2** - HTML template rendering

## 🎨 Web Interface Features

- **Chat-like Interface**: Real-time Q&A with conversation history
- **Session Memory**: Maintains conversation per user session
- **Source Attribution**: Shows which document chunks were used
- **Reset Option**: Clear conversation and start fresh

## 🔐 Security Notes

- API keys stored in `.env` (not in version control)
- Session management uses IP address (use proper auth for production)
- GROQ API key should never be committed to git

## 📈 Performance Optimization Tips

1. **Embedding Model**: all-MiniLM-L6-v2 is lightweight but accurate
2. **Vector Search**: FAISS uses optimized similarity search (cosine)
3. **Chunk Size**: 1000 tokens balances context richness and precision
4. **Temperature**: 0.2 prevents hallucinations while staying factual
5. **K-value**: 3 documents provides sufficient context without noise

## 🐛 Troubleshooting

### FAISS Index Not Found
- Run `python -m app.ingestion` to create vector store

### API Key Invalid
- Verify `GROQ_API_KEY` is set correctly in `config.py`
- Check Groq account and API key validity

### Slow Response Times
- Ensure internet connection for Groq API calls
- Check system resources during embedding generation

### Import Errors
- Verify all dependencies installed: `pip install -r requirements.txt`
- Check Python version (3.10+ required)

## 📝 License

This project is provided as-is for educational and commercial use.

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Create a feature branch
2. Make changes and test thoroughly
3. Submit a pull request with detailed description

## 📧 Support

For issues or questions, please open an issue on the repository.

---

**Last Updated**: December 1, 2025

**Version**: 1.0.0
