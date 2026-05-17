import re

import requests
from bs4 import BeautifulSoup


def fetch_text(url: str, max_chars: int = 4000) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "alphallm/0.1"},
        timeout=15,
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]
