import streamlit as st
from parser import DocumentParser
from rag import RAGPipeline

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="AI Document Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document Chatbot")
st.write("Upload a document and chat with it using Ollama (English / Spanish).")

# -----------------------------
# Session State
# -----------------------------
if "rag" not in st.session_state:
    st.session_state.rag = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("Upload Document")

    language = st.selectbox(
        "🤖 Response Language",
        ["English", "Spanish"]
    )

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=[
            "pdf",
            "docx",
            "txt",
            "zip",
            "png",
            "jpg",
            "jpeg",
            "bmp",
            "tiff"
        ]
    )

    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.session_state.rag = None
        st.rerun()

# -----------------------------
# Process Document
# -----------------------------
if uploaded_file is not None and st.session_state.rag is None:

    with st.spinner("Reading document..."):

        parser = DocumentParser()

        document_text = parser.parse(uploaded_file)

    # -----------------------------
    # DEBUG OUTPUT
    # -----------------------------
    st.subheader("🔍 OCR / Extracted Text Debug")

    st.write("Characters Extracted:", len(document_text))

    st.text_area(
        "Extracted Text",
        document_text,
        height=300
    )

    if len(document_text.strip()) == 0:
        st.error("❌ No text was extracted from the document.")
        st.stop()

    # -----------------------------
    # Build RAG
    # -----------------------------
    with st.spinner("Creating embeddings..."):

        rag = RAGPipeline()

        rag.build_index(document_text)

        st.session_state.rag = rag

    st.success("✅ Document Ready!")

# -----------------------------
# Display Chat
# -----------------------------
for role, message in st.session_state.chat_history:

    with st.chat_message(role):
        st.markdown(message)

# -----------------------------
# User Input
# -----------------------------
question = st.chat_input("Ask a question about your document")

if question:

    st.session_state.chat_history.append(("user", question))

    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.rag is None:

        answer = "⚠️ Please upload a document first."

    else:

        with st.spinner("Thinking..."):

            answer = st.session_state.rag.ask(
                question,
                language
            )

    st.session_state.chat_history.append(("assistant", answer))

    with st.chat_message("assistant"):
        st.markdown(answer)