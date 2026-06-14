from dotenv import load_dotenv
import os
import shutil

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()


def create_vector_store(text_chunks):


    # if os.path.exists("chroma_db"):
    #     shutil.rmtree("chroma_db")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    vector_store = Chroma.from_texts(
        texts=text_chunks,
        embedding=embeddings,
        # persist_directory="chroma_db"
    )

    return vector_store

def get_vector_store():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    db = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    return db

