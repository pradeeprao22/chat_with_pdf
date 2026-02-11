from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS

def load_vectorstore():
    embeddings = MistralAIEmbeddings(
        model="mistral-embed"
    )

    vectorstore = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore