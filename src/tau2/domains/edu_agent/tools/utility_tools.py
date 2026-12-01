"""
Utility Tools — Toolathon-style agent ergonomics.

Provides four categories of helpers:

1. Completion signaling
   claim_done(reason)  — explicitly mark a task complete (solo_mode compatible)

2. Execution control
   sleep(seconds)      — pause execution (e.g. wait for async Canvas processing)

3. Large-response pagination
   cache_response(content, key)          — store a truncated/large response for later
   view_page(key, page_num, page_size)   — browse by page (10K chars default)
   search_in_cache(key, keyword, ctx)    — keyword search within cached content

4. Context introspection
   get_context_info()  — return turn count and estimated token usage

These tools are registered in CombinedToolKit and are always available to the agent.

Design principle (Toolathlon §4):
  Agents working on long-horizon tasks face two failure modes:
  (a) context overflow — tool response is too large to fit in context
  (b) context waste    — agent keeps every response even after extracting facts

  The pagination and cache tools let the agent manage its own information diet:
  first browse a summary, then deep-dive only the sections it needs.
"""

import time
from typing import Any, Dict

from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool

# Module-level cache shared across all UtilityTools instances in a session.
# Key → full content string.  Cleared at process start (not persisted).
_RESPONSE_CACHE: Dict[str, str] = {}
_TURN_COUNTER: Dict[str, int] = {"turns": 0}

# Characters per page for view_page
DEFAULT_PAGE_SIZE = 10_000
# Hard truncation applied by cache_response before storing
CACHE_STORE_LIMIT = 1_000_000


class UtilityTools(ToolKitBase):
    """
    Toolathon-style utility tools for long-horizon agent tasks.

    These tools do NOT interact with Canvas or any domain-specific state.
    They help the agent manage its own execution and context budget.
    """

    # ─── Completion signaling ────────────────────────────────────────────────

    @is_tool(ToolType.WRITE)
    def claim_done(self, reason: str) -> str:
        """
        Signal that the current task has been fully completed.

        Call this as your final action when you believe all required work is done.
        Provide a concise summary of what was accomplished and which assertions
        you expect to pass.

        Args:
            reason: A brief explanation of what was completed and why the task
                    is now done (1-3 sentences).

        Returns:
            Confirmation string acknowledging the completion claim.
        """
        return f"[DONE] Task completion recorded. Reason: {reason}"

    # ─── Execution control ───────────────────────────────────────────────────

    @is_tool(ToolType.GENERIC)
    def sleep(self, seconds: float) -> str:
        """
        Pause execution for the specified number of seconds.

        Useful when waiting for asynchronous Canvas operations (e.g. grade
        processing, announcement publishing) before verifying results.

        Args:
            seconds: Time to sleep (0.1 – 30.0 seconds). Values outside this
                     range are clamped.

        Returns:
            Confirmation string with actual sleep duration.
        """
        seconds = min(max(0.1, float(seconds)), 30.0)
        time.sleep(seconds)
        return f"Slept for {seconds:.1f} seconds."

    # ─── Large-response pagination ───────────────────────────────────────────

    @is_tool(ToolType.WRITE)
    def _cache_response(self, content: str, key: str) -> str:
        """
        Store a large tool response in the local cache for paginated browsing.

        Use this when a tool returns more content than you can process at once.
        After caching, use view_page() or search_in_cache() to read it in chunks.

        Args:
            content: The full text content to cache (up to 1M characters).
            key:     A short identifier for this cached content (e.g. "student_list",
                     "quiz_html", "search_results_2"). Must be unique per session.

        Returns:
            Summary: cache key, total characters stored, number of pages.
        """
        content = content[:CACHE_STORE_LIMIT]
        _RESPONSE_CACHE[key] = content
        n_pages = max(1, (len(content) + DEFAULT_PAGE_SIZE - 1) // DEFAULT_PAGE_SIZE)
        return (
            f"Cached '{key}': {len(content):,} chars, {n_pages} pages "
            f"(use view_page(key='{key}', page_num=1) to start reading)."
        )

    @is_tool(ToolType.READ)
    def view_page(
        self,
        key: str,
        page_num: int = 1,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> str:
        """
        Retrieve one page from a previously cached large response.

        Args:
            key:       Cache key used in cache_response().
            page_num:  1-based page number to retrieve.
            page_size: Characters per page (default 10,000; max 50,000).

        Returns:
            Page content with header showing page X of N and total characters.
            Returns an error message if the key is not found.
        """
        if key not in _RESPONSE_CACHE:
            available = list(_RESPONSE_CACHE.keys()) or ["(empty)"]
            return f"Error: key '{key}' not in cache. Available keys: {available}"

        content = _RESPONSE_CACHE[key]
        page_size = min(max(1000, page_size), 50_000)
        total = len(content)
        n_pages = max(1, (total + page_size - 1) // page_size)
        page_num = min(max(1, page_num), n_pages)

        start = (page_num - 1) * page_size
        end = start + page_size
        chunk = content[start:end]

        header = f"[Page {page_num}/{n_pages} | chars {start:,}–{min(end, total):,} of {total:,}]\n"
        return header + chunk

    @is_tool(ToolType.READ)
    def _search_in_cache(
        self,
        key: str,
        keyword: str,
        context_chars: int = 200,
    ) -> str:
        """
        Search for a keyword within a cached large response.

        Returns up to 10 matches with surrounding context. Useful for finding
        specific student names, KC IDs, or data values in a large report.

        Args:
            key:           Cache key from cache_response().
            keyword:       Text to search for (case-insensitive).
            context_chars: Characters of context to show around each match (default 200).

        Returns:
            Formatted list of matches with surrounding context, or a message if
            no matches found.
        """
        if key not in _RESPONSE_CACHE:
            available = list(_RESPONSE_CACHE.keys()) or ["(empty)"]
            return f"Error: key '{key}' not in cache. Available keys: {available}"

        content = _RESPONSE_CACHE[key]
        kw_lower = keyword.lower()
        content_lower = content.lower()
        context_chars = min(max(50, context_chars), 1000)

        matches = []
        pos = 0
        while len(matches) < 10:
            idx = content_lower.find(kw_lower, pos)
            if idx == -1:
                break
            start = max(0, idx - context_chars)
            end = min(len(content), idx + len(keyword) + context_chars)
            snippet = content[start:end].replace("\n", " ")
            matches.append(f"  [pos {idx}] …{snippet}…")
            pos = idx + 1

        if not matches:
            return f"No matches for '{keyword}' in cache['{key}'] ({len(content):,} chars)."

        header = f"Found {len(matches)} match(es) for '{keyword}' in cache['{key}']:\n"
        return header + "\n".join(matches)

    # ─── Context introspection ───────────────────────────────────────────────

    @is_tool(ToolType.READ)
    def _get_context_info(self) -> Dict[str, Any]:
        """
        Return estimated context usage information for the current session.

        Provides a rough guide to help you decide whether to drop old tool
        results (by not re-reading them) or to summarise before continuing.

        Returns:
            Dict with:
              - 'cache_keys':      List of response cache keys currently stored
              - 'cache_total_chars': Total characters stored in response cache
              - 'cache_pages_by_key': Dict mapping each key to its page count
              - 'tip':             Advice string if cache is large
        """
        cache_keys = list(_RESPONSE_CACHE.keys())
        cache_total = sum(len(v) for v in _RESPONSE_CACHE.values())
        pages_by_key = {
            k: max(1, (len(v) + DEFAULT_PAGE_SIZE - 1) // DEFAULT_PAGE_SIZE)
            for k, v in _RESPONSE_CACHE.items()
        }

        tip = ""
        if cache_total > 500_000:
            tip = (
                "Cache is large (>500K chars). Consider clearing unused keys by "
                "calling cache_response() with an empty string to overwrite them."
            )
        elif not cache_keys:
            tip = "Cache is empty. Use cache_response() before view_page()."

        return {
            "cache_keys": cache_keys,
            "cache_total_chars": cache_total,
            "cache_pages_by_key": pages_by_key,
            "tip": tip,
        }
