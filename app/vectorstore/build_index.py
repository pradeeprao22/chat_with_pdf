from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from app.loaders.pdf_loader import load_and_split_pdf

docs = load_and_split_pdf("data/company_policy.pdf")

embeddings = MistralAIEmbeddings(
    model="mistral-embed"
)
vectorstore = FAISS.from_documents(docs, embeddings)

vectorstore.save_local("faiss_index")