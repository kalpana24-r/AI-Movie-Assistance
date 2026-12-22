
# AI Movie Assistant

## Project Overview

AI Movie Assistant is an AI-powered movie recommendation system that recommends movies based on user preferences and genres.

It combines Large Language Models, semantic search and vector databases to provide relevant movie recommendations.

## Technologies Used

- Python
- LangChain
- Groq Llama 3.3
- Qdrant Vector Database
- Hugging Face Embeddings
- Sentence Transformers
- Pandas

## Key Features

- Movie recommendations based on user queries.
- Semantic search for finding relevant movies.
- Movie information retrieval from a CSV dataset.
- AI-generated explanations for movie recommendations.
- Interactive command-line interface.

## Project Workflow

1. Load movie dataset using Pandas.
2. Convert movie details into documents.
3. Generate embeddings using Hugging Face.
4. Store movie embeddings in Qdrant.
5. Retrieve relevant movies through similarity search.
6. Generate recommendations using Groq Llama 3.3.

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/ai-movie-assistant.git
```

Move into the project directory:

```bash
cd ai-movie-assistant
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Create a `.env` file in the project folder.

Add your Groq API key:

```text
GROQ_API_KEY=your_actual_api_key
```

## Dataset

Place `merged_dataset.csv` in the project folder.

The dataset must contain these columns:

- name
- genres
- rating

## Run the Project

```bash
python ai_movie_assistant.py
```

Type `quit` to exit the application.
