"""
File: rag/rag_search.py
Purpose: Search and fetch research papers (metadata + abstracts) from arXiv API.
Previous Step: agent/planner.py (asks to search papers).
Next Step: agent/loop.py (agent uses fetched papers to decide model improvements).
"""

import requests

def search_papers(query="machine learning", max_results=3):
    """
    Search arXiv for papers based on query.
    Returns a list of dicts {title, summary, link}.
    """
    url = f"http://export.arxiv.org/api/query?search_query=all:{query}&start=0&max_results={max_results}"
    response = requests.get(url)

    if response.status_code != 200:
        return [{"error": f"Failed to fetch papers (status {response.status_code})"}]

    # very lightweight parse
    entries = []
    for item in response.text.split("<entry>")[1:]:
        title = item.split("<title>")[1].split("</title>")[0].strip()
        summary = item.split("<summary>")[1].split("</summary>")[0].strip()
        link = item.split("<id>")[1].split("</id>")[0].strip()
        entries.append({"title": title, "summary": summary, "link": link})

    return entries
