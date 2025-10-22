import requests
from pathlib import Path
from urllib.parse import quote

# ---------- CORE Download ----------
def try_core_download(doi_or_id):
    core_url = f"https://core.ac.uk/download/pdf/{doi_or_id}.pdf"
    try:
        r = requests.get(core_url, timeout=15)
        if r.status_code == 200:
            return r.content
    except:
        pass
    return None

# ---------- OpenAlex Fallback ----------
def try_openalex(doi_or_title):
    base = "https://api.openalex.org/works"
    if doi_or_title.startswith("10."):
        q = f"{base}/https://doi.org/{doi_or_title}"
    else:
        q = f"{base}?filter=title.search:{quote(doi_or_title)}"
    try:
        r = requests.get(q, timeout=15)
        r.raise_for_status()
        data = r.json()
        if "results" in data:
            for result in data["results"]:
                pdf_url = result.get("primary_location", {}).get("pdf_url")
                if pdf_url:
                    pdf_resp = requests.get(pdf_url)
                    if pdf_resp.status_code == 200:
                        return pdf_resp.content
        elif "primary_location" in data and data["primary_location"].get("pdf_url"):
            pdf_url = data["primary_location"]["pdf_url"]
            pdf_resp = requests.get(pdf_url)
            if pdf_resp.status_code == 200:
                return pdf_resp.content
    except Exception as e:
        print("OpenAlex fallback failed:", e)
    return None

# ---------- Semantic Scholar Fallback ----------
def try_semantic_scholar(title):
    base = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": title, "limit": 1, "fields": "title,url,openAccessPdf"}
    try:
        r = requests.get(base, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        if data.get("data"):
            pdf_url = data["data"][0].get("openAccessPdf", {}).get("url")
            if pdf_url:
                pdf_resp = requests.get(pdf_url)
                if pdf_resp.status_code == 200:
                    return pdf_resp.content
    except Exception as e:
        print("Semantic Scholar fallback failed:", e)
    return None

# ---------- CrossRef Fallback ----------
def try_crossref(doi_or_title):
    base = "https://api.crossref.org/works"
    q = f"{base}?query.title={quote(doi_or_title)}" if not doi_or_title.startswith("10.") else f"{base}/{doi_or_title}"
    try:
        r = requests.get(q, timeout=15)
        r.raise_for_status()
        data = r.json()
        if "message" in data:
            return data["message"]
    except Exception as e:
        print("CrossRef fallback failed:", e)
    return None


# ---------- MAIN DOWNLOAD WRAPPER ----------
def download_with_fallback(doi_or_title, core_id=None, save_dir="src/pdf_processing/downloads"):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = doi_or_title.replace("/", "_").replace(":", "_")[:100] + ".pdf"
    filepath = save_dir / filename

    print(f"\n⬇️ Trying to download: {doi_or_title}")

    # 1. Try CORE
    if core_id:
        pdf = try_core_download(core_id)
        if pdf:
            filepath.write_bytes(pdf)
            print(f"✅ Downloaded from CORE: {filename}")
            return filepath

    # 2. Try OpenAlex
    pdf = try_openalex(doi_or_title)
    if pdf:
        filepath.write_bytes(pdf)
        print(f"✅ Downloaded from OpenAlex: {filename}")
        return filepath

    # 3. Try Semantic Scholar
    pdf = try_semantic_scholar(doi_or_title)
    if pdf:
        filepath.write_bytes(pdf)
        print(f"✅ Downloaded from Semantic Scholar: {filename}")
        return filepath

    # 4. Try CrossRef (metadata only)
    meta = try_crossref(doi_or_title)
    if meta:
        print(f"⚠️ No PDF found, but metadata retrieved from CrossRef.")
        (save_dir / (filename + ".json")).write_text(str(meta))
        return None

    print(f"❌ No PDF found for: {doi_or_title}")
    return None


# ---------- Example ----------
if __name__ == "__main__":
    # Example: either a DOI or a title
    download_with_fallback(
        doi_or_title="10.1016/j.eswa.2024.123456",  # Example DOI
        core_id="235421657"
    )

    download_with_fallback(
        doi_or_title="Deep Learning for Medical Imaging"
    )
