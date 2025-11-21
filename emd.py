# emd.py
import cohere
import numpy as np
from typing import List, Dict
import os

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "YOUR_COHERE_KEY")


class MovieEmbeddings:
    def __init__(self, movies: List[Dict], api_key: str = COHERE_API_KEY):
        """
        movies: list of movie dicts (title, genre, summary, synopsis)
        api_key: Cohere API key
        """
        self.movies = movies
        self.client = cohere.ClientV2(api_key=api_key)
        self.embeddings = None  # list of vectors

    def create_embeddings(self):
        """
        Compute embeddings for all movies (based on summary, title, genre).
        Stores embeddings in self.embeddings
        """
        embed_input = [
            {"content": [{"type": "text", "text": f"{m.get('title','')} | "
                                                   f"{', '.join(m.get('genre', []))} | "
                                                   f"{m.get('summary','')}"}]}
            for m in self.movies
        ]
        response = self.client.embed(
            inputs=embed_input,
            model="embed-v4.0",
            input_type="search_document",
            output_dimension=1024,
            embedding_types=["float"]
        )
        self.embeddings = response.embeddings.float

    def compute_query_embedding(self, query: str):
        """
        Compute embedding vector for a user query string
        """
        query_input = [{"content": [{"type": "text", "text": query}]}]
        res = self.client.embed(
            inputs=query_input,
            model="embed-v4.0",
            input_type="search_query",
            output_dimension=1024,
            embedding_types=["float"]
        )
        return res.embeddings.float[0]

    def search_top_k(self, query: str, k: int = 10):
        """
        Returns top-k movies by cosine similarity with query embedding
        """
        if self.embeddings is None:
            raise ValueError("Embeddings not created yet. Call create_embeddings() first.")

        query_emb = self.compute_query_embedding(query)
        query_emb = np.array(query_emb)

        scores = []
        for emb in self.embeddings:
            doc_emb = np.array(emb)
            score = np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))
            scores.append(score)

        # Sort by similarity descending
        top_idxs = np.argsort(scores)[::-1][:min(k, len(self.movies))]
        top_movies = [self.movies[i] for i in top_idxs]
        return top_movies
