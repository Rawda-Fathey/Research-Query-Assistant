import requests

def search_crossref(query, rows=5):
    """
    Search CrossRef for authorized, peer-reviewed paper metadata.
    Args:
        query (str): Research topic (e.g. "reinforcement learning for healthcare")
        rows (int): Number of results to return
    Returns:
        List of dictionaries with paper info
    """
    url = "https://api.crossref.org/works"
    params = {
        "query": query,
        "rows": rows,
        "filter": "type:journal-article"
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    papers = []
    for item in data["message"]["items"]:
        papers.append({
            "title": item.get("title", ["No title"])[0],
            "authors": [a.get("family", "") for a in item.get("author", []) if "family" in a],
            "doi": item.get("DOI"),
            "published": item.get("issued", {}).get("date-parts", [[None]])[0][0],
            "journal": item.get("container-title", ["Unknown"])[0],
            "url": item.get("URL")
        })
    return papers

# Example usage
if __name__ == "__main__":
    results = search_crossref("machine learning for medical diagnosis", rows=3)
    for paper in results:
        print(f"📘 {paper['title']}\n🔗 DOI: {paper['doi']}\n")
