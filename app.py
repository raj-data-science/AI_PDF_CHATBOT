import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

st.title("AI PDF Chatbot")

pdf = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if pdf:

    reader = PdfReader(pdf)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    st.write("Number of Chunks:", len(chunks))

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectors = embedding_model.embed_documents(chunks)

    st.success("Embeddings Created Successfully")

    st.write("Number of Vectors:", len(vectors))

    st.write("Vector Dimension:", len(vectors[0]))

    vector_store = FAISS.from_texts(chunks,embedding_model)
        
    question = st.text_input(
        "Ask a question"
    )
    if question:
        docs = vector_store.similarity_search(
            question,
            k=3
        )
        context = "\n".join(
            [doc.page_content for doc in docs]
        )
        prompt = f"""
        Answer using the context below.
        Context:
        {context}
        Question:
        {question}
        """
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        response = llm.invoke(prompt)
        st.write(response.content)
