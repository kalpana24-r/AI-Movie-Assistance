
import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq


# =====================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "Groq API key not found. Add GROQ_API_KEY to your .env file."
    )


# =====================================
# 2. LOAD MOVIE DATASET
# =====================================

dataset_path = BASE_DIR / "merged_dataset.csv"

if not dataset_path.exists():
    raise FileNotFoundError(
        "merged_dataset.csv not found in the project folder."
    )

movies = pd.read_csv(dataset_path)

# Remove unnecessary columns if available
movies = movies.drop(
    columns=["run_length", "movie_rated", "release_date"],
    errors="ignore"
)

# Check required columns
required_columns = ["name", "genres", "rating"]

for column in required_columns:
    if column not in movies.columns:
        raise ValueError(f"Missing required dataset column: {column}")

movies = movies.dropna(subset=required_columns)

print("Movie dataset loaded successfully!")
print("Total movies:", len(movies))


# =====================================
# 3. CONVERT MOVIES INTO DOCUMENTS
# =====================================

documents = []

for _, row in movies.iterrows():

    text = f"""
    Title: {row['name']}

    Genre: {row['genres']}

    IMDb Rating: {row['rating']}

    Movie Information:
    This is a {row['genres']} movie named {row['name']}
    with IMDb rating {row['rating']}.
    """

    documents.append(
        Document(
            page_content=text,
            metadata={
                "title": str(row["name"]),
                "genre": str(row["genres"])
            }
        )
    )

print("Movie documents created successfully!")


# =====================================
# 4. CREATE HUGGING FACE EMBEDDINGS
# =====================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# =====================================
# 5. STORE DOCUMENTS IN QDRANT
# =====================================

vector_store = QdrantVectorStore.from_documents(

    documents=documents,

    embedding=embedding_model,

    location=":memory:",

    collection_name="movies"
)

print("Movies stored successfully in Qdrant!")


# =====================================
# 6. INITIALIZE GROQ LLM
# =====================================

llm = ChatGroq(

    api_key=GROQ_API_KEY,

    model="llama-3.3-70b-versatile",

    temperature=0.7
)

print("Groq LLM initialized successfully!")


# =====================================
# 7. SYSTEM PROMPT
# =====================================

SYSTEM_PROMPT = """
You are an AI Movie Assistant.

You are an expert in movies of all genres.

Your responsibilities:

1. Recommend suitable movies based on user preferences.
2. Explain why each movie matches the user's interests.
3. Never reveal movie spoilers.
4. Recommend only movies from the retrieved movie information.
5. Be friendly and helpful.
6. Recommend up to 5 movies whenever possible.
7. Do not invent movie titles or ratings.
"""


# =====================================
# 8. MOVIE RECOMMENDATION FUNCTION
# =====================================

def recommend_movies(question):

    results = vector_store.similarity_search(
        question,
        k=5
    )

    if not results:
        print("No matching movies found.")
        return

    context = ""

    for movie in results:

        context += movie.page_content
        context += "\n\n"

    messages = [

        SystemMessage(
            content=SYSTEM_PROMPT
        ),

        HumanMessage(
            content=f"""
Retrieved Movie Information:

{context}

User Question:

{question}

Recommend suitable movies using only the
retrieved information.
"""
        )

    ]

    response = llm.invoke(messages)

    print("\n========== AI MOVIE ASSISTANT ==========\n")

    print(response.content)

    print("\n========================================")


# =====================================
# 9. MAIN PROGRAM
# =====================================

print("\nWelcome to AI Movie Assistant!")

print("Ask me about movies or enter a genre.")
print("Type 'quit' to exit.")

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "quit":
        print("Thank you for using AI Movie Assistant!")
        break

    if not question:
        print("Please enter a movie genre or question.")
        continue

    try:
        recommend_movies(question)

    except Exception as error:
        print("Something went wrong:", error)
