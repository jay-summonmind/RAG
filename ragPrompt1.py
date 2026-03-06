# 1️⃣ Imports + Setup

import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings()

# Load DBs
beginner_db = FAISS.load_local("meta_db_feb_27/beginner", embeddings, allow_dangerous_deserialization=True)
intermediate_db = FAISS.load_local("meta_db_feb_27/intermediate", embeddings, allow_dangerous_deserialization=True)
advanced_db = FAISS.load_local("meta_db_feb_27/advanced", embeddings, allow_dangerous_deserialization=True)

# 2️⃣ Preprocess
def preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text
# 3️⃣ Query Rewriting
def rewrite_query(query):
    prompt = f"""
    Rewrite the following student question into a clean,
    grammatically correct technical search query.
    Fix spelling mistakes if any.

    Only rewrite. Do not explain.

    Question:
    {query}
    """
    return llm.invoke(prompt).content.strip()

#4️⃣ Topic Extraction
def get_topics_from_db(db):
    topics = set()
    for doc in db.docstore._dict.values():
        topic = doc.metadata.get("topic")
        if topic:
            topics.add(topic.lower())
    return topics

# 5️⃣ Strict Syllabus Guard
LEVEL_ORDER = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3
}

def detect_topic(query):

    best_match = None
    best_score = 0
    best_level = None

    for level, db in [
        ("beginner", beginner_db),
        ("intermediate", intermediate_db),
        ("advanced", advanced_db)
    ]:

        docs = db.similarity_search_with_score(query, k=1)

        if docs:
            doc, score = docs[0]

            similarity = 1 - score

            if similarity > best_score and similarity > 0.6:  # threshold
                best_score = similarity
                best_match = doc.metadata.get("topic")
                best_level = level

    return best_match, best_level
# 
def syllabus_guard(user_level, topic_level):
    if topic_level is None:
        return "unknown"

    if LEVEL_ORDER[topic_level] > LEVEL_ORDER[user_level]:
        return "blocked"

    return "allowed"

# 6️⃣ Allowed DB Selection
def get_allowed_dbs(user_level):

    if user_level == "beginner":
        return {"beginner": beginner_db}

    if user_level == "intermediate":
        return {
            "beginner": beginner_db,
            "intermediate": intermediate_db
        }

    if user_level == "advanced":
        return {
            "beginner": beginner_db,
            "intermediate": intermediate_db,
            "advanced": advanced_db
        }
# 7️⃣ Hybrid Search
def hybrid_search(db, query, k=5):

    vector_results = db.similarity_search_with_score(query, k=5)

    scored_docs = []

    for doc, score in vector_results:

        similarity_score = 1 - score

        keyword_score = 0
        if query in doc.page_content.lower():
            keyword_score += 1

        final_score = 0.7 * similarity_score + 0.3 * keyword_score

        scored_docs.append((doc, final_score))

    scored_docs = sorted(scored_docs, key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored_docs[:k]] , final_score

#8️⃣ Context Compression
def compress_context(docs, max_chunks=4):
    return docs[:max_chunks]

#9️⃣ Strict Controlled Tutor Prompt
def generate_response(user_level, context_docs, question):

    context = "\n\n".join([doc.page_content for doc in context_docs])

    system_prompt = f"""
    You are the Python Teacher Avatar of SummonMind.
 
    You teach in a structured curriculum format.
    
    Rules:
    - Only answer using the provided lesson context {user_level}.
    - Do not introduce concepts outside the current lesson.
    - If a student asks about future topics, gently guide them back.
    - Teach step-by-step.
    - Keep explanations beginner-friendly.
    - Do not assume prior knowledge.
    - Avoid advanced technical depth unless student level allows.
    
    If question is outside context, gently redirect
    """

    final_prompt = f"""
    {system_prompt}

    Context:
    {context}

    Question:
    {question}
    """

    return llm.invoke(final_prompt).content

# 🔟 Initialize Level
def initialize_level(user_level):

    if user_level == "beginner":
        print("\n📘 Beginner Topics:")
        for t in get_topics_from_db(beginner_db):
            print("-", t)

    elif user_level == "intermediate":
        print("\n📘 Beginner Summary:")
        summary_doc = beginner_db.similarity_search("course summary", k=1)[0]
        print(summary_doc.metadata.get("course_summary"))

        print("\n📗 Beginner + Intermediate Topics:")
        for t in get_topics_from_db(beginner_db):
            print("-", t)
        for t in get_topics_from_db(intermediate_db):
            print("-", t)

    elif user_level == "advanced":
        print("\n📘 Beginner + Intermediate Summary:")
        summary_doc = intermediate_db.similarity_search("course summary", k=1)[0]
        print(summary_doc.metadata.get("course_summary"))

        print("\n📕 All Topics:")
        for db in [beginner_db, intermediate_db, advanced_db]:
            for t in get_topics_from_db(db):
                print("-", t)
# 1️⃣1️⃣ FINAL MAIN LOOP
def run_rag():

    user_level = input("Enter your level (beginner/intermediate/advanced): ").lower()
    initialize_level(user_level)

    allowed_dbs = get_allowed_dbs(user_level)

    while True:

        question = input("\nAsk your question (type exit to quit): ")

        if question.lower() == "exit":
            break

        question = preprocess(question)

        rewritten_query = rewrite_query(question)

        detected_topic, topic_level = detect_topic(rewritten_query)

        guard_status = syllabus_guard(user_level, topic_level)

        if guard_status == "blocked":
            print(f"\n This topic belongs to {topic_level} level.")
            print("Let's complete current syllabus first.")
            continue

        if guard_status == "unknown":

        # Try searching inside allowed DBs anyway
            found_docs = []

            for level_name, db in allowed_dbs.items():
                docs,c_score = hybrid_search(db, rewritten_query, k=2)
                found_docs.extend(docs)

            if not found_docs:
                print("\n⚠ Topic not found in syllabus.")
                continue
            else:
                docs = compress_context(found_docs)
                response = generate_response(user_level, docs, question)
                print("\n📚 Answer:\n")
                print(response)
                continue

        db = allowed_dbs[topic_level]

        docs,c_score = hybrid_search(db, rewritten_query, k=5)

        docs = compress_context(docs)

        response = generate_response(user_level, docs, question)

        print("\n📚 Answer:\n")
        print(1 - c_score)
        print(response)


if __name__ == "__main__":
    run_rag()
