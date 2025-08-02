import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
import asyncio

from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

load_dotenv()
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

def load_file(file_path, file_type):
    if file_type == ".txt":
        return TextLoader(file_path).load()
    elif file_type == ".pdf":
        return PyPDFLoader(file_path).load()
    elif file_type == ".docx":
        return Docx2txtLoader(file_path).load()
    elif file_type in [".ppt", ".pptx"]:
        return UnstructuredPowerPointLoader(file_path).load()
    else:
        raise ValueError("Unsupported file type")

# Store documents in session state, not the full chain
if "docs" not in st.session_state:
    st.session_state.docs = None

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

st.set_page_config(page_title="AskMyFile", layout="wide")
st.title("📄 Upload a Document & Chat with Gemini RAG Bot")
st.markdown("Supported formats: `.txt`, `.pdf`, `.docx`, `.ppt/.pptx`")
st.markdown("###### *by Priyanka Kondamadugu*")

if "messages" not in st.session_state:
    st.session_state.messages = []

# File uploader
uploaded_file = st.file_uploader("Upload your file", type=["txt", "pdf", "docx", "ppt", "pptx"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name
    file_type = os.path.splitext(file_path)[1].lower()

    try:
        documents = load_file(file_path, file_type)
        splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        docs = splitter.split_documents(documents)
        st.session_state.docs = docs
        st.success(f"✅ Document processed: {len(docs)} chunks loaded.")
    except Exception as e:
        st.error(f"⚠️ Failed to process document: {e}")
        st.session_state.docs = None

# Chat messages UI
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("💬 Hello!What questions you have regading document?")

if prompt:
    if st.session_state.docs is None:
        st.warning("⚠️ Please upload and process a document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Create and run the whole chain on the SAME event loop here:
        async def ask_question(docs, query):
            embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
            vectorstore = FAISS.from_documents(docs, embedding=embeddings)
            retriever = vectorstore.as_retriever()
            llm = ChatGoogleGenerativeAI(model="models/gemini-2.0-flash", temperature=0)
            rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
            response = await rag_chain.ainvoke({"query": query})
            return response['result']

        with st.chat_message("assistant"):
            with st.spinner("🤖 Thinking..."):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    answer = loop.run_until_complete(ask_question(st.session_state.docs, prompt))
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    answer = f"⚠️ Error during query:\n{str(e)}"
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)
