import os
from PyPDF2 import PdfReader
# from langchain.embeddings import HuggingFaceEmbeddings
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# from llama_index.embeddings import LangchainEmbedding
# from llama_index.legacy.embeddings.langchain import LangchainEmbedding


from langchain_community.vectorstores import FAISS
# from langchain.text_splitter import CharacterTextSplitter  
from langchain_text_splitters import CharacterTextSplitter  
from config import GROQ_API_KEY

PDF_PATH = "app/data/about_rag.pdf"
VECTORSTORE_PATH = "app/vectorstore"

def read_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)

def chunk_text_with_splitter(text, chunk_size=1000, chunk_overlap=100):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_text(text)
    clean_chunks = [c for c in chunks if isinstance(c, str) and c.strip()]
    return clean_chunks

def ingest_pdf():
    text = read_pdf(PDF_PATH)
    chunks = chunk_text_with_splitter(text)
    print(f"Total sanitized chunks: {len(chunks)}")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.from_texts(chunks, embeddings)
    db.save_local(VECTORSTORE_PATH)
    print(f"Vector store saved to: {VECTORSTORE_PATH}")

if __name__ == "__main__":
    ingest_pdf()