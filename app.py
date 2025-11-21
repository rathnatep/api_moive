from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import os
import json

from emd import MovieEmbeddings
from rerank import LLMReranker

# ------------------------------
# Load environment variables
# ------------------------------
load_dotenv()  # loads .env in the same folder
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

if not COHERE_API_KEY:
    raise ValueError("Cohere API key not found. Set COHERE_API_KEY in .env")

# ------------------------------
# Load movie JSON
# ------------------------------
DATA_FILE = os.path.join("data", "movies.json")
with open(DATA_FILE, "r", encoding="utf-8") as f:
    movies = json.load(f)

# Only on-showing movies for embeddings
showing_movies = [m for m in movies if m.get("onShowing") is True]

# ------------------------------
# Initialize embedding engine once
# ------------------------------
movie_embedder = MovieEmbeddings(showing_movies, api_key=COHERE_API_KEY)
movie_embedder.create_embeddings()  # expensive, do only once

# ------------------------------
# Initialize LLM reranker
# ------------------------------
reranker = LLMReranker(api_key=COHERE_API_KEY)

# ------------------------------
# Flask setup
# ------------------------------
app = Flask(__name__)
CORS(app)

# ------------------------------
# GET all movies
# ------------------------------
@app.route("/movies", methods=["GET"])
def get_movies():
    """Return all movies as JSON"""
    return jsonify(movies)

# ------------------------------
# POST smart semantic search
# ------------------------------
@app.route("/search-ai", methods=["POST"])
def search_ai():
    """Accepts JSON: { "query": "<user query>" }"""
    data = request.json
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Query required"}), 400

    try:
        # Only use showing movies
        showing_movies = [m for m in movies if m.get("onShowing")]

        # Update embedder movies (do NOT recompute embeddings)
        movie_embedder.movies = showing_movies

        # Top-k using embeddings
        top_candidates = movie_embedder.search_top_k(query, k=10)

        # LLM reranker to re-sort by relevance
        ranked = reranker.rerank(query, top_candidates)

        return jsonify(ranked)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------------------
# Root route
# ------------------------------
@app.route("/")
def root():
    return jsonify({"status": "ok"})

# ------------------------------
# Run app
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))  # default to 5000 for local dev
    app.run(debug=True, host="0.0.0.0", port=port)
