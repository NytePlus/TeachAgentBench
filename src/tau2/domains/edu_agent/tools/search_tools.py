"""
Search Tools — web search and academic paper search.

Mode is controlled by the EDU_SEARCH_MODE environment variable:
  "snapshot" (default) — deterministic-first: return pre-recorded results from
                         data/tau2/domains/edu_agent/fixtures/search_snapshots/ and
                         curated source packs; strict mode prevents live fallback
  "local"              — real HTTP calls to local search server (port 10002)
                         mirrors the WebArena approach: self-hosted corpus,
                         deterministic, no internet required
  "live"               — real HTTP calls to DuckDuckGo / SerpAPI / Semantic Scholar
  "record"             — make live calls AND save results as snapshots

Local server setup:
  python3 scripts/local_search_server.py &   # starts on port 10002
  export EDU_SEARCH_MODE=local
  export EDU_SEARCH_URL=http://localhost:10002
"""

import hashlib
import json
from typing import Dict, List, Optional

import requests

from tau2.domains.edu_agent.utils import (
    ENABLE_SOURCE_PACK,
    SEARCH_MODE,
    SEARCH_URL,
    SERPAPI_KEY,
    SNAPSHOT_DIR,
    SOURCE_PACK_PATH,
    STRICT_SNAPSHOT,
)
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool

_SOURCE_PACK_CACHE: Optional[dict] = None


def _snapshot_key(method: str, query: str, **kwargs) -> str:
    """Stable hash key for a search call."""
    payload = json.dumps({"method": method, "query": query, **kwargs}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _load_snapshot(key: str) -> Optional[object]:
    path = SNAPSHOT_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def _save_snapshot(key: str, result: object) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOT_DIR / f"{key}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))


def _load_source_pack() -> dict:
    """Load deterministic source anchors used when an exact snapshot is absent."""
    global _SOURCE_PACK_CACHE
    if _SOURCE_PACK_CACHE is None:
        if ENABLE_SOURCE_PACK and SOURCE_PACK_PATH.exists():
            _SOURCE_PACK_CACHE = json.loads(SOURCE_PACK_PATH.read_text())
        else:
            _SOURCE_PACK_CACHE = {"groups": []}
    return _SOURCE_PACK_CACHE


def _snapshot_is_usable(result: object) -> bool:
    """Treat empty/error snapshots as misses so curated packs can repair them."""
    if result is None:
        return False
    if isinstance(result, list):
        if not result:
            return False
        first = result[0] if result else {}
        if isinstance(first, dict):
            haystack = " ".join(
                str(first.get(k, "")) for k in ("title", "snippet", "abstract")
            ).lower()
            if (
                "search unavailable" in haystack
                or "local search unavailable" in haystack
            ):
                return False
    return True


def _source_pack_results(
    method: str,
    query: str,
    num_results: int = 5,
) -> Optional[List[Dict]]:
    """Return deterministic curated results for semantically matching queries."""
    query_text = query.lower().replace("-", " ")
    best_group: Optional[dict] = None
    best_score = 0
    for group in _load_source_pack().get("groups", []):
        score = 0
        for keyword in group.get("keywords", []):
            keyword_text = str(keyword).lower().replace("-", " ")
            if keyword_text and keyword_text in query_text:
                score += max(1, len(keyword_text.split()))
        if score > best_score:
            best_score = score
            best_group = group

    if not best_group or best_score <= 0:
        return None

    key = "paper_results" if method == "search_papers" else "web_results"
    results = list(best_group.get(key) or [])
    if not results:
        return None
    return results[:num_results]


def _missing_search_result(method: str, query: str, key: str) -> List[Dict]:
    """Deterministic miss payload used in strict snapshot mode."""
    message = (
        "No deterministic search snapshot or curated source-pack match is available "
        f"for query={query!r}; snapshot_key={key}."
    )
    if method == "search_papers":
        return [
            {
                "title": "Deterministic academic search source missing",
                "authors": [],
                "year": None,
                "abstract": message,
                "url": "",
                "citation_count": 0,
            }
        ]
    return [
        {
            "title": "Deterministic web search source missing",
            "url": "",
            "snippet": message,
        }
    ]


class SearchTools(ToolKitBase):
    """
    Tools for retrieving information from the web and academic sources.

    Used for:
      - Curriculum design: finding latest research on a topic
      - Updating course materials with current knowledge
      - Checking factual claims before including in assessments

    Mode (EDU_SEARCH_MODE):
      "live"     — real network calls (non-deterministic)
      "snapshot" — deterministic pre-recorded results / source packs
      "record"   — live calls + saves snapshots for future use
    """

    def __init__(
        self,
        serpapi_key: Optional[str] = None,
        db=None,
        mode: Optional[str] = None,
        search_url: Optional[str] = None,
    ):
        super().__init__(db)
        self._serpapi_key = serpapi_key or SERPAPI_KEY
        self._mode = mode or SEARCH_MODE
        self._search_url = (search_url or SEARCH_URL).rstrip("/")

    # ── Web search ─────────────────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def web_search(self, query: str, num_results: int = 5) -> List[Dict]:
        """
        Search the web for current information on a topic.

        Use this to:
          - Find the latest developments in a research area for curriculum updates
          - Verify factual claims before including them in assessments
          - Discover teaching resources, worked examples, or explanations

        Args:
            query:       Search query string.
            num_results: Number of results to return (1-10).

        Returns:
            List of result dicts with keys: 'title', 'url', 'snippet'.
        """
        num_results = min(max(1, num_results), 10)
        key = _snapshot_key("web_search", query, num_results=num_results)

        if self._mode == "local":
            return self._local_web_search(query, num_results)

        if self._mode == "snapshot":
            cached = _load_snapshot(key)
            if _snapshot_is_usable(cached):
                return cached
            packed = _source_pack_results("web_search", query, num_results)
            if packed is not None:
                return packed
            if STRICT_SNAPSHOT:
                return _missing_search_result("web_search", query, key)
            print(
                f"[SearchTools] WARN: no snapshot/source pack for web_search({query!r}); falling back to live."
            )

        if self._serpapi_key:
            result = self._serpapi_search(query, num_results)
        else:
            result = self._ddg_search(query, num_results)

        if self._mode == "record":
            _save_snapshot(key, result)
        return result

    def _local_web_search(self, query: str, n: int) -> List[Dict]:
        """Query the local search server (WebArena-style self-hosted corpus)."""
        try:
            resp = requests.get(
                f"{self._search_url}/search",
                params={"q": query, "n": n},
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return [{"title": "Local search unavailable", "url": "", "snippet": str(e)}]

    def _local_search_papers(
        self, query: str, n: int, year_min: Optional[int]
    ) -> List[Dict]:
        """Query the local papers endpoint."""
        try:
            params: Dict = {"q": query, "n": n}
            if year_min:
                params["year_min"] = year_min
            resp = requests.get(
                f"{self._search_url}/papers",
                params=params,
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return [
                {
                    "title": "Local search unavailable",
                    "url": "",
                    "abstract": str(e),
                    "authors": [],
                    "year": None,
                    "citation_count": 0,
                }
            ]

    def _serpapi_search(self, query: str, n: int) -> List[Dict]:
        resp = requests.get(
            "https://serpapi.com/search",
            params={
                "q": query,
                "num": n,
                "api_key": self._serpapi_key,
                "engine": "google",
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("organic_results", [])[:n]:
            results.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
            )
        return results

    def _ddg_search(self, query: str, n: int) -> List[Dict]:
        """DuckDuckGo Instant Answers API (free fallback, limited results)."""
        try:
            resp = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            # RelatedTopics as main source
            for topic in data.get("RelatedTopics", [])[:n]:
                if "Text" in topic and "FirstURL" in topic:
                    results.append(
                        {
                            "title": topic.get("Text", "")[:100],
                            "url": topic.get("FirstURL", ""),
                            "snippet": topic.get("Text", ""),
                        }
                    )
            if not results and data.get("Abstract"):
                results.append(
                    {
                        "title": data.get("Heading", query),
                        "url": data.get("AbstractURL", ""),
                        "snippet": data.get("Abstract", ""),
                    }
                )
            return results[:n]
        except Exception as e:
            return [{"title": "Search unavailable", "url": "", "snippet": str(e)}]

    @is_tool(ToolType.READ)
    def fetch_page_text(self, url: str, max_chars: int = 3000) -> str:
        """
        Fetch the text content of a web page (strips HTML tags).

        Use this after web_search to read the full content of a promising
        result (e.g., a Wikipedia article, a course page, a research abstract).

        Args:
            url:       Full URL to fetch.
            max_chars: Maximum characters to return (default 3000).

        Returns:
            Plain text content of the page, truncated to max_chars.
        """
        key = _snapshot_key("fetch_page_text", url, max_chars=max_chars)

        if self._mode == "snapshot":
            cached = _load_snapshot(key)
            if cached is not None:
                return cached
            if STRICT_SNAPSHOT:
                return (
                    "No deterministic page snapshot is available for "
                    f"url={url!r}; snapshot_key={key}."
                )
            print(
                f"[SearchTools] WARN: no snapshot for fetch_page_text({url!r}); falling back to live."
            )

        try:
            from bs4 import BeautifulSoup

            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            # Remove script/style tags
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
            result = text[:max_chars]
        except Exception as e:
            result = f"Error fetching page: {e}"

        if self._mode == "record":
            _save_snapshot(key, result)
        return result

    # ── Academic paper search ─────────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def search_papers(
        self,
        query: str,
        num_results: int = 5,
        year_min: Optional[int] = None,
    ) -> List[Dict]:
        """
        Search for academic papers using the Semantic Scholar API (free, no key needed).

        Use this to:
          - Find research supporting a pedagogical approach
          - Check the current state of a field before updating course materials
          - Discover key papers to recommend to advanced students

        Args:
            query:       Paper search query (title words, topic, author).
            num_results: Number of results (1-10).
            year_min:    Optional minimum publication year filter (e.g., 2020).

        Returns:
            List of paper dicts with: 'title', 'authors', 'year', 'abstract',
            'url', 'citation_count'.
        """
        num_results = min(max(1, num_results), 10)
        key = _snapshot_key(
            "search_papers", query, num_results=num_results, year_min=year_min
        )

        if self._mode == "local":
            return self._local_search_papers(query, num_results, year_min)

        if self._mode == "snapshot":
            cached = _load_snapshot(key)
            if _snapshot_is_usable(cached):
                return cached
            packed = _source_pack_results("search_papers", query, num_results)
            if packed is not None:
                return packed
            if STRICT_SNAPSHOT:
                return _missing_search_result("search_papers", query, key)
            print(
                f"[SearchTools] WARN: no snapshot/source pack for search_papers({query!r}); falling back to live."
            )

        params = {
            "query": query,
            "limit": num_results,
            "fields": "title,authors,year,abstract,externalIds,citationCount",
        }
        if year_min:
            params["year"] = f"{year_min}-"
        try:
            resp = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params=params,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for paper in data.get("data", []):
                doi = (paper.get("externalIds") or {}).get("DOI", "")
                url = f"https://doi.org/{doi}" if doi else ""
                results.append(
                    {
                        "title": paper.get("title", ""),
                        "authors": [a["name"] for a in paper.get("authors", [])],
                        "year": paper.get("year"),
                        "abstract": (paper.get("abstract") or "")[:500],
                        "url": url,
                        "citation_count": paper.get("citationCount", 0),
                    }
                )
        except Exception as e:
            results = [{"title": "Search unavailable", "url": "", "snippet": str(e)}]

        if self._mode == "record":
            _save_snapshot(key, results)
        return results
