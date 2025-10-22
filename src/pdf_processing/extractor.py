from pathlib import Path
from PyPDF2 import PdfReader
import re


def clean_text(text: str) -> str:
    """
    Clean extracted text by removing extra spaces, non-ASCII characters,
    and redundant symbols.
    """
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces/newlines with one space
    text = re.sub(r'[^A-Za-z0-9.,;:()?\-\'" ]+', ' ', text)  # Keep only readable characters
    return text.strip()


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Read and extract full text from a given PDF file.
    If extraction fails, returns an empty string.
    """
    try:
        reader = PdfReader(str(pdf_path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
        return clean_text(text)
    except Exception as e:
        print(f"❌ Failed to extract text from {pdf_path.name}: {e}")
        return ""


def process_all_pdfs(pdf_dir="downloads", output_dir="data/texts"):
    """
    Loop through all PDF files in the given directory,
    extract their text, clean it, and save it as .txt files.
    """
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_file in pdf_dir.glob("*.pdf"):
        print(f"📖 Extracting text from: {pdf_file.name}")
        text = extract_text_from_pdf(pdf_file)
        if text:
            out_file = output_dir / (pdf_file.stem + ".txt")
            out_file.write_text(text, encoding="utf-8")
            print(f"✅ Text saved at: {out_file}")
        else:
            print(f"⚠️ No text extracted from: {pdf_file.name}")


if __name__ == "__main__":
    process_all_pdfs()
