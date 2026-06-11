import requests
from app.core.config import settings
from app.core.logger import logger
from app.core.exceptions import WebSearchError, EmptySearchQueryError

DDGO_URL = "https://api.duckduckgo.com/"


def web_search(query: str, max_results: int | None = None) -> dict:
    max_results = max_results if max_results is not None else settings.search_max_results
    if not query or not query.strip():
        raise EmptySearchQueryError()
    logger.info(f"web_search | query={query[:80]}")
    try:
        r = requests.get(
            DDGO_URL,
            params={"q": query.strip(), "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=settings.search_timeout,
        )
        r.raise_for_status()
        data   = r.json()
        answer = data.get("AbstractText") or data.get("Answer") or data.get("Definition") or ""
        results = []
        for item in data.get("RelatedTopics", [])[:max_results * 2]:
            if "Topics" in item:
                for sub in item["Topics"][:2]:
                    parsed = _parse_result(sub)
                    if parsed:
                        results.append(parsed)
            else:
                parsed = _parse_result(item)
                if parsed:
                    results.append(parsed)
        return {"query": query, "answer": answer, "results": results[:max_results], "source": "DuckDuckGo"}
    except requests.exceptions.ConnectionError:
        raise WebSearchError("No internet connection.")
    except requests.exceptions.Timeout:
        raise WebSearchError("Search timed out.")
    except (EmptySearchQueryError, WebSearchError):
        raise
    except Exception as e:
        raise WebSearchError(f"Search failed: {e}")


def _parse_result(item: dict) -> dict | None:
    text = item.get("Text", "")
    url  = item.get("FirstURL", "")
    if not text and not url:
        return None
    parts   = text.split(" - ", 1)
    title   = parts[0].strip() if len(parts) > 1 else text[:60]
    snippet = parts[1].strip() if len(parts) > 1 else text
    return {"title": title, "url": url, "snippet": snippet}


def search_and_format(query: str, max_results: int | None = None) -> str:
    try:
        data = web_search(query, max_results)
    except (WebSearchError, EmptySearchQueryError) as e:
        return f"Search error: {e}"
    lines = [f'Search results for: "{data["query"]}"', ""]
    if data.get("answer"):
        lines += [f"Quick answer: {data['answer']}", ""]
    if not data["results"]:
        lines.append("No results found.")
        return "\n".join(lines)
    for i, r in enumerate(data["results"], 1):
        lines += [f"{i}. {r['title']}", f"   {r['snippet']}", f"   🔗 {r['url']}" if r["url"] else "", ""]
    return "\n".join(lines).strip()