import os
from dataclasses import dataclass
from urllib.parse import unquote, urlparse, parse_qs

import requests
from bs4 import BeautifulSoup


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def brave_search(query: str, count: int = 5) -> list[SearchResult]:
    api_key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not api_key:
        return []

    response = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        params={"q": query, "count": count},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    results = data.get("web", {}).get("results", [])
    return [
        SearchResult(
            title=item.get("title", ""),
            url=item.get("url", ""),
            snippet=item.get("description", ""),
        )
        for item in results
    ]


def wikipedia_search(query: str, count: int = 5, lang: str = "pl") -> list[SearchResult]:
    response = requests.get(
        f"https://{lang}.wikipedia.org/w/api.php",
        params={
            "action": "opensearch",
            "search": query,
            "limit": count,
            "namespace": 0,
            "format": "json",
        },
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    titles = data[1] if len(data) > 1 else []
    snippets = data[2] if len(data) > 2 else []
    urls = data[3] if len(data) > 3 else []
    return [
        SearchResult(title=title, url=url, snippet=snippet)
        for title, snippet, url in zip(titles, snippets, urls)
    ]


def duckduckgo_html_search(query: str, count: int = 10) -> list[SearchResult]:
    response = requests.get(
        "https://html.duckduckgo.com/html/",
        params={"q": query},
        headers={"User-Agent": "alphallm/0.1"},
        timeout=20,
    )
    response.raise_for_status()
    return parse_duckduckgo_html(response.text, count=count)


def parse_duckduckgo_html(html: str, count: int = 10) -> list[SearchResult]:
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for node in soup.select(".result"):
        title_node = node.select_one(".result__title a")
        snippet_node = node.select_one(".result__snippet")
        if not title_node:
            continue

        title = title_node.get_text(" ", strip=True)
        url = _clean_duckduckgo_url(title_node.get("href", ""))
        snippet = snippet_node.get_text(" ", strip=True) if snippet_node else ""
        if title and url:
            results.append(SearchResult(title=title, url=url, snippet=snippet))
        if len(results) >= count:
            break
    return results


def local_web_search(
    query: str,
    count: int = 5,
    encyclopedia_query: str | None = None,
) -> list[SearchResult]:
    results = []

    try:
        results.extend(wikipedia_search(encyclopedia_query or query, count=count))
    except Exception:
        pass

    if len(results) < count:
        try:
            results.extend(duckduckgo_html_search(query, count=count))
        except Exception:
            pass

    return _dedupe_results(results)[:count]


def _clean_duckduckgo_url(url: str) -> str:
    if url.startswith("//"):
        url = f"https:{url}"
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return unquote(target)
    return url


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    seen = set()
    deduped = []
    for result in results:
        key = result.url.rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(result)
    return deduped
