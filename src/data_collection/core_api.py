import requests

CORE_API_KEY = ""  # optional (some features require a key)
BASE_URL = "https://api.core.ac.uk/v3/search/outputs"

def search_core(query, limit=5):
    params = {
        "q": query,
        "page": 1,
        "pageSize": limit,
        "metadata": True,  # to include metadata
        # optionally: "has_full_text": True
    }
    headers = {}
    if CORE_API_KEY:
        headers["Authorization"] = CORE_API_KEY

    resp = requests.get(BASE_URL, params=params, headers=headers)
    resp.raise_for_status()
    data = resp.json()

    results = []
    for item in data.get("results", []):
        results.append({
            "title": item.get("title"),
            "authors": item.get("authors"),
            "year": item.get("year"),
            "doi": item.get("doi"),
            "fulltext_url": item.get("version").get("fulltext_url") if item.get("version") else None
        })
    return results

if __name__ == "__main__":
    papers = search_core("deep learning medical imaging", limit=3)
    for p in papers:
        print(p)
