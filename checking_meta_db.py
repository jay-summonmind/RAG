import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

embedding = OpenAIEmbeddings()

# Database load karo (level change kar sakte ho)
db = FAISS.load_local(
    "meta_db_feb_27/beginner",
    embedding,
    allow_dangerous_deserialization=True
)

print("DB Loaded")
print("Total Chunks:", db.index.ntotal)

print("\nMetadata Structure Sample:\n")

# FAISS ke internal docstore se documents nikalo
all_docs = list(db.docstore._dict.values())

# First 3 documents ka metadata print karo
for i, doc in enumerate(all_docs[:15]):
    print(f"----- Document {i+1} -----")
    print(doc.page_content)
    print("=======")
    print(doc.metadata)
    print()
    print()