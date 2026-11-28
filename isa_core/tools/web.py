"""Web tools: fetch + DuckDuckGo HTML search. Stdlib only, no API key.

TLS is always verified. On Android, Python may ship without a CA store, so the
certifi bundle is used when installed (add `certifi` to buildozer requirements).
"""

from __future__ import annotations

import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

USER_AGENT = "ISA-Agent/2.0 (+local research assistant)"


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._depth:
            self._depth -= 1

    def handle_data(self, data):
        if not self._depth:
            s = data.strip()
            if s:
                self._parts.append(s)

    def text(self) -> str:
        return "\n".join(self._parts)


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _check_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are allowed, got: {parsed.scheme or 'none'}")
    if not parsed.netloc:
        raise ValueError("URL has no host")


def web_fetch(url: str, max_chars: int = 8000, timeout: float = 15) -> str:
    _check_url(url)
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            ctype = resp.headers.get("Content-Type", "") or ""
            raw = resp.read(max_chars * 4).decode(charset, errors="replace")
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return f"URL error: {e.reason}"
    text = raw
    if "html" in ctype:
        ex = _TextExtractor()
        try:
            ex.feed(raw)
            text = ex.text()
        except Exception:
            text = raw
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n[truncated at {max_chars} chars]"
    return text


_LINK = re.compile(r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', re.S)
_SNIP = re.compile(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', re.S)
_TAG = re.compile(r"<[^>]+>")


def web_search(query: str, max_results: int = 5, timeout: float = 15) -> str:
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            html = resp.read(200_000).decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as e:
        return f"Search error: {e}"
    links, snips = _LINK.findall(html), _SNIP.findall(html)
    out = []
    for i, (href, title) in enumerate(links[:max_results]):
        real = href
        m = re.search(r"uddg=([^&]+)", href)
        if m:
            real = urllib.parse.unquote(m.group(1))
        snippet = _TAG.sub("", snips[i]).strip() if i < len(snips) else ""
        out.append(f"[{i + 1}] {_TAG.sub('', title).strip()}\n    URL: {real}\n    {snippet}")
    return "\n\n".join(out) if out else f"No results for: {query}"
