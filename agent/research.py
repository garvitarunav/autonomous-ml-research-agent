# agent/research.py
"""
Purpose: Fetch live research papers from arXiv and Semantic Scholar.
Previous: Called by agent/planner.py when planner wants relevant papers.
Next: Returns a list of paper dicts back to agent/planner.py (title, summary, link, source).
"""
import requests
import xml.etree.ElementTree as ET
from typing import List, Dict

class ResearchFetcher:
    def __init__(self):
        self.arxiv_url = "http://export.arxiv.org/api/query"
        self.semantic_url = "https://api.semanticscholar.org/graph/v1/paper/search"

    def fetch_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        params = {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        }
        try:
            r = requests.get(self.arxiv_url, params=params, timeout=10)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            papers = []
            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns).text.strip() if entry.find("atom:title", ns) is not None else ""
                summary = entry.find("atom:summary", ns).text.strip() if entry.find("atom:summary", ns) is not None else ""
                link = entry.find("atom:id", ns).text.strip() if entry.find("atom:id", ns) is not None else ""
                papers.append({"title": title, "summary": summary, "link": link, "source": "arxiv"})
            return papers
        except Exception as e:
            return [{"title": "arXiv fetch error", "summary": str(e), "link": "", "source": "arxiv"}]

    def fetch_semantic_scholar(self, query: str, max_results: int = 3) -> List[Dict]:
        params = {
            "query": query,
            "fields": "title,abstract,url,year,citationCount",
            "limit": max_results
        }
        try:
            r = requests.get(self.semantic_url, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            papers = []
            for item in data.get("data", []):
                papers.append({
                    "title": item.get("title"),
                    "summary": item.get("abstract"),
                    "link": item.get("url") or item.get("paperId"),
                    "year": item.get("year"),
                    "citations": item.get("citationCount"),
                    "source": "semantic_scholar"
                })
            return papers
        except Exception as e:
            return [{"title": "Semantic Scholar fetch error", "summary": str(e), "link": "", "source": "semantic_scholar"}]

    def fetch_research(self, task: str, max_results: int = 3) -> List[Dict]:
        """
        task: one of "classification","regression","nlp","vision","tabular"
        returns combined list from arXiv + Semantic Scholar
        """
        query_map = {
            "classification": "machine learning classification",
            "regression": "machine learning regression",
            "nlp": "natural language processing deep learning",
            "vision": "computer vision deep learning",
            "tabular": "tabular data machine learning"
        }
        q = query_map.get(task, "machine learning")
        a = self.fetch_arxiv(q, max_results=max_results)
        s = self.fetch_semantic_scholar(q, max_results=max_results)
        return a + s
