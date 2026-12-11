"""RAG core: load -> clean -> chunk -> embed -> Chroma -> retrieve -> structured answer (+fallback, +memory)."""

# حل مشكلة sqlite القديمة على Streamlit Cloud (مطلوبة لـ Chroma)
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import re
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

DATA_DIR = Path(__file__).parent / "data"
DB_DIR = str(Path(__file__).parent / "chroma_db")
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # يدعم العربي والإنجليزي
PRIMARY_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"


# 1) Load + Clean
def clean_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)  # رموز تحكم غريبة
    text = re.sub(r"[ \t]+", " ", text)                         # مسافات زيادة
    text = re.sub(r"\n{3,}", "\n\n", text)                      # أسطر فاضية كتير
    return text.strip()

def load_documents() -> List[Document]:
    docs = []
    for p in sorted(DATA_DIR.glob("*.txt")):
        docs.append(Document(page_content=clean_text(p.read_text(encoding="utf-8")),
                             metadata={"source": p.name}))
    return docs


# 2) Chunk + Embed + Chroma
def build_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if Path(DB_DIR).exists() and any(Path(DB_DIR).iterdir()):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(load_documents())
    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)

vectorstore = build_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# 3) Structured output
class RAGAnswer(BaseModel):
    answer: str = Field(description="The answer, using ONLY the context. If missing, say it is not available.")
    found: bool = Field(description="True only if the context contains the answer.")
    sources: List[str] = Field(description="File names of the context chunks actually used. Empty if found is false.")


# 4) LLMs + fallback
primary = ChatGroq(model=PRIMARY_MODEL, temperature=0)
backup = ChatGroq(model=FALLBACK_MODEL, temperature=0)

answer_llm = primary.with_structured_output(RAGAnswer).with_fallbacks(
    [backup.with_structured_output(RAGAnswer)]
)
text_llm = primary.with_fallbacks([backup])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant that answers ONLY from the provided context.\n"
     "- If the answer is not in the context, set found=false, sources=[] and answer that the information "
     "is not available in the knowledge base. Never use outside knowledge.\n"
     "- Reply in the same language as the question.\n"
     "- In sources, list the file names (source) of the chunks you used.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
answer_chain = ANSWER_PROMPT | answer_llm

CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's last question as a standalone question using the chat history. "
               "Return only the rewritten question, in the same language."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
condense_chain = CONDENSE_PROMPT | text_llm | StrOutputParser()


# 5) Memory
_sessions: dict[str, InMemoryChatMessageHistory] = {}

def get_history(session_id: str) -> InMemoryChatMessageHistory:
    return _sessions.setdefault(session_id, InMemoryChatMessageHistory())


def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(f"[source: {d.metadata['source']}]\n{d.page_content}" for d in docs)


def ask(question: str, session_id: str = "default") -> RAGAnswer:
    history = get_history(session_id)
    recent = history.messages[-6:]                                  # آخر 3 تبادلات بس
    standalone = condense_chain.invoke({"history": recent, "question": question}) if recent else question
    docs = retriever.invoke(standalone)
    result: RAGAnswer = answer_chain.invoke(
        {"context": format_docs(docs), "history": recent, "question": question}
    )
    valid = {d.metadata["source"] for d in docs}                    # نشيل أي مصدر الموديل اخترعه
    result.sources = [s for s in result.sources if s in valid] if result.found else []
    history.add_user_message(question)
    history.add_ai_message(result.answer)
    return result
