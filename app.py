import streamlit as st

from utils.pdf_loader import extract_text_from_pdfs
from utils.text_splitter import get_text_chunks
from utils.vector_store import create_vector_store, get_vector_store
from utils.qa_chain import get_response

st.set_page_config(page_title="Multi PDF QA")

st.title("📚 Multi PDF Question Answering System")


# ----------------------------
# Function to answer questions
# ----------------------------
def user_input(user_question):

    db = st.session_state["vector_store"]

    docs = db.similarity_search(
        user_question,
        k=3
    )

    st.write("### Retrieved Documents")
    st.write(f"Documents Found: {len(docs)}")

    for i, doc in enumerate(docs):
        st.write(f"#### Document {i+1}")
        st.write(doc.page_content[:500])

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    answer = get_response(
        context,
        user_question
    )

    st.write("## Answer")
    st.write(answer)


# ----------------------------
# Session State
# ----------------------------
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False


# ----------------------------
# PDF Upload
# ----------------------------
pdf_docs = st.file_uploader(
    "Upload PDF Files",
    accept_multiple_files=True,
    type="pdf"
)


# ----------------------------
# Process PDFs
# ----------------------------
if st.button("Process PDFs"):

    if pdf_docs:

        raw_text = extract_text_from_pdfs(pdf_docs)

        st.subheader("Extracted Text Preview")

        st.text_area(
            "Extracted Text",
            raw_text[:2000],
            height=300
        )

        chunks = get_text_chunks(raw_text)

        st.success("Chunks Created Successfully!")

        st.write(f"Total Chunks: {len(chunks)}")


        vector_store = create_vector_store(chunks)

        st.session_state["vector_store"] = vector_store

        st.success("Embeddings Created and Stored Successfully!")

        st.session_state.pdf_processed = True

        st.subheader("Sample Chunks")

        for i, chunk in enumerate(chunks[:5]):
            st.write(f"Chunk {i+1}")
            st.text(chunk[:500])

    else:
        st.warning("Please upload PDFs")


# ----------------------------
# Ask Questions
# ----------------------------
if st.session_state.pdf_processed:

    st.subheader("Ask Questions")

    user_question = st.text_input(
        "Ask a Question from the PDFs"
    )

    if user_question:

        if "vector_store" in st.session_state:
            user_input(user_question)

        else:
            st.warning(
            "Please process PDFs first.")