import os
import copy
import re
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()

# =====================================================
# CONFIG
# =====================================================

MODEL_NAME = "gpt-4o-mini"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

embedding = OpenAIEmbeddings()
llm = ChatOpenAI(model=MODEL_NAME)


# ==========================================
# CLEANING THE TEXT
# ==========================================
def clean_text(text):

    # Remove weird unicode characters
    text = text.encode("utf-8", "ignore").decode()
    
    # removing the emojies
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)

    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove repeated bullets
    text = re.sub(r'●+', '●', text)

    # Normalize newlines
    text = re.sub(r'\n+', '\n', text)
    
    # removing page no
    text = re.sub(r'Page\s*\d+', '', text)
    
    

    return text.strip()

# =====================================================
# LOAD + SPLIT PDF
# =====================================================

def load_and_split_pdf(path):

    loader = PyPDFLoader(path)
    docs = loader.load()

    # CLEAN EACH PAGE BEFORE SPLITTING
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(docs)

# =====================================================
# TOPIC DETECTION PER CHUNK
# =====================================================

def detect_chunk_topic(text):

    prompt = f"""
Identify the main Python topic of this content.
Return only short topic name like:
loops, functions, list, oop, decorators, etc.


Content:
{text[:800]}

Topic:
"""

    return llm.invoke(prompt).content.strip().lower()

# =====================================================
# GENERATE SUMMARY
# =====================================================

def generate_summary(docs):

    combined_text = "\n".join([doc.page_content for doc in docs])
    length_combined_text=len(combined_text)

    prompt = f"""
Summarize this python learning content clearly.

Content:
{combined_text[:length_combined_text]}

Summary:
"""

    return llm.invoke(prompt).content.strip()

# =====================================================
# ADD METADATA
# =====================================================

def add_metadata(docs, level, summary, difficulty):

    enriched_docs = []

    for i, doc in enumerate(docs):

        topic = detect_chunk_topic(doc.page_content)

        doc.metadata = {
            "level": level,
            "difficulty": difficulty,
            "topic": topic,  
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "course_summary": summary,
            "chunk_id": f"{level}_{i}"
        }

        enriched_docs.append(doc)

        print(f"{level} | Chunk {i} | Topic: {topic}")

    return enriched_docs

# =====================================================
# LOAD ALL LEVEL DOCS (SPLIT FIRST)
# =====================================================

beginner_docs_raw = load_and_split_pdf("beginner_python.pdf")
intermediate_docs_raw = load_and_split_pdf("intermediate_python.pdf")
advanced_docs_raw = load_and_split_pdf("Advanced_python.pdf")

# =====================================================
# GENERATE CUMULATIVE SUMMARIES
# =====================================================

summary_beginner = generate_summary(beginner_docs_raw)

summary_intermediate = generate_summary(
    beginner_docs_raw + intermediate_docs_raw
)

summary_advanced = generate_summary(
    beginner_docs_raw + intermediate_docs_raw + advanced_docs_raw
)


# =====================================================
# ADD METADATA (Preserving Your Original Logic)
# =====================================================

# Beginner → only beginner


beginner_docs = add_metadata(
    copy.deepcopy(beginner_docs_raw),
    "beginner",
    summary_beginner,
    1
)

# Intermediate → beginner + intermediate
combined_intermediate_raw = beginner_docs_raw + intermediate_docs_raw

combined_intermediate = add_metadata(
    copy.deepcopy(beginner_docs_raw + intermediate_docs_raw),
    "intermediate",
    summary_intermediate,
    2
)

# Advanced → beginner + intermediate + advanced
combined_advanced_raw = (
    beginner_docs_raw +
    intermediate_docs_raw +
    advanced_docs_raw
)

combined_advanced = add_metadata(
    copy.deepcopy(
        beginner_docs_raw +
        intermediate_docs_raw +
        advanced_docs_raw
    ),
    "advanced",
    summary_advanced,
    3
)

# =====================================================
# CREATE FAISS DATABASES
# =====================================================

db_beginner = FAISS.from_documents(
    beginner_docs,
    embedding
)

db_beginner.save_local("meta_db_feb_27/beginner")


db_intermediate = FAISS.from_documents(
    combined_intermediate,
    embedding
)

db_intermediate.save_local("meta_db_feb_27/intermediate")


db_advanced = FAISS.from_documents(
    combined_advanced,
    embedding
)

db_advanced.save_local("meta_db_feb_27/advanced")


print("\nDatabase created with cumulative summary + topic metadata ")