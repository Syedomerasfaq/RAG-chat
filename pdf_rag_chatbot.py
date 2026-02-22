import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(page_title="PdfKit RAG Chatbot", page_icon="🤖")
st.title("🤖 PdfKit RAG Chatbot")

load_dotenv()

# ---------------------------------------------------
# Session State
# ---------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------
# Cached Resource Loaders
# ---------------------------------------------------

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

@st.cache_resource
def load_vectorstore():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(BASE_DIR, "pdkkit_db")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Vector DB not found at {db_path}")

    embeddings = load_embeddings()

    vectorstore = FAISS.load_local(
        db_path,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore

@st.cache_resource
def load_llm():
    return ChatOllama(model="deepseek-r1:latest")

# ---------------------------------------------------
# Load Resources (Only Once)
# ---------------------------------------------------
try:
    vectorstore = load_vectorstore()
except Exception as e:
    st.error(f"Error loading vector DB: {e}")
    st.stop()

llm = load_llm()

# ---------------------------------------------------
# Prompt
# ---------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Use ONLY the provided context to answer the question. "
     "If the answer is not in the context, say 'I don't know'."),
    ("placeholder", "{chat_history}"),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

# ---------------------------------------------------
# Display Chat History
# ---------------------------------------------------
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# ---------------------------------------------------
# Chat Input
# ---------------------------------------------------
question = st.chat_input("Ask a question about the document...")

if question:

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.chat_history.append(HumanMessage(content=question))

    with st.spinner("Thinking..."):

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )

        docs = retriever.invoke(question)

        if not docs:
            answer = "No relevant documents found."
        else:
            context_text = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            chain = prompt | llm

            response = chain.invoke({
                "question": question,
                "context": context_text,
                "chat_history": st.session_state.chat_history[:-1]
            })

            answer = response.content

    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.chat_history.append(AIMessage(content=answer))