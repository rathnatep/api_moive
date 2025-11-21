# rerank.py
import cohere
import yaml
from typing import List, Dict
import os

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "YOUR_COHERE_KEY")


class LLMReranker:
    def __init__(self, api_key: str = COHERE_API_KEY, model: str = "rerank-v3.5"):
        """
        api_key: Cohere API key
        model: rerank model
        """
        self.client = cohere.ClientV2(api_key=api_key)
        self.model = model

    @staticmethod
    def to_yaml(movie: Dict) -> str:
        """
        Convert a movie dict to YAML string (keep order)
        """
        return yaml.dump(movie, sort_keys=False)

    def rerank(self, query: str, movies: List[Dict], top_n: int = 2) -> List[Dict]:
        """
        Rerank movie list based on LLM scoring
        Returns list of movie dicts with added 'rerank_score'
        """
        docs = [self.to_yaml(m) for m in movies]

        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=docs,
            top_n=min(top_n, len(docs))
        )

        results = []
        for r in response.results:
            movie = movies[r.index]
            movie = movie.copy()  # avoid modifying original
            movie["rerank_score"] = r.relevance_score
            results.append(movie)

        # Sort by score descending
        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results
