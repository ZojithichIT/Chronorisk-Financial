"""Causal Financial News & Macro RAG store with RSS ingestion and offline fallback."""

from __future__ import annotations

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import httpx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.logging import get_logger

logger = get_logger(__name__)

_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("Yahoo SPY", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY&region=US&lang=en-US"),
    ("Yahoo QQQ", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=QQQ&region=US&lang=en-US"),
    ("CafeF VN", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("Vietstock VN", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
)

_POS_WORDS = {
    "surge", "rally", "gain", "gains", "bullish", "inflow", "inflows", "approval",
    "approved", "adopt", "adoption", "growth", "rebound", "breakout", "record",
    "cooling", "dovish", "easing", "support", "upgrade", "strong",
    "tăng", "bứt", "khởi", "tích", "mua", "hồi", "lạc", "vượt",
}
_NEG_WORDS = {
    "crash", "drop", "plunge", "selloff", "sell-off", "bearish", "outflow", "outflows",
    "hack", "exploit", "bankruptcy", "lawsuit", "sec", "ban", "tariff", "tariffs",
    "hawkish", "hike", "inflation", "recession", "liquidation", "liquidations", "fear",
    "warning", "slump", "default", "volatility", "uncertainty",
    "giảm", "sập", "bán", "ròng", "thủng", "rủi", "lo", "lạm", "lỗ",
}
_EVENT_RISK_WORDS = {
    "fomc", "fed", "cpi", "ppi", "nfp", "payroll", "rate", "rates", "sec", "etf",
    "tariff", "tariffs", "liquidation", "liquidations", "hack", "exploit", "halving",
    "expiry", "options", "geopolitical", "inflation", "earnings", "treasury",
    "lãi", "suất", "tỷ", "giá", "vnindex", "fpt", "nhnn",
}

_POS_PHRASES: tuple[str, ...] = (
    "rate cut",
    "etf inflow",
    "etf inflows",
    "short squeeze",
    "all time high",
    "all-time high",
    "mua ròng",
    "lãi suất giảm",
    "tăng trưởng mạnh",
)
_NEG_PHRASES: tuple[str, ...] = (
    "rate hike",
    "etf outflow",
    "etf outflows",
    "flash crash",
    "bank run",
    "margin call",
    "black swan",
    "bán ròng",
    "lãi suất tăng",
    "thủng đáy",
)
_NEGATION_WORDS = {"not", "no", "never", "without", "fails", "failed", "unlikely", "không", "chưa"}


@dataclass(frozen=True)
class NewsDocument:
    """Timestamped news article with domain sentiment and event-risk scores."""

    title: str
    source: str
    url: str
    published_utc: pd.Timestamp
    sentiment_score: float
    event_risk_score: float
    relevance_score: float = 0.0


def score_headline(title: str) -> tuple[float, float]:
    """Score a financial headline into (sentiment_score in [-1, 1], event_risk_score in [0, 1])."""
    lower = title.lower()
    raw_tokens = [tok.strip(".,:;!?()[]{}\"'") for tok in lower.split()]
    tokens = {tok for tok in raw_tokens if tok}

    pos = 0
    neg = 0
    for idx, tok in enumerate(raw_tokens):
        if not tok:
            continue
        window_prev = raw_tokens[max(0, idx - 2) : idx]
        negated = any(prev in _NEGATION_WORDS for prev in window_prev)
        if tok in _POS_WORDS:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in _NEG_WORDS:
            if negated:
                pos += 1
            else:
                neg += 1

    for phrase in _POS_PHRASES:
        if phrase in lower:
            pos += 2
    for phrase in _NEG_PHRASES:
        if phrase in lower:
            neg += 2

    raw_sent = (pos - neg) / max(pos + neg, 1)
    sentiment = float(np.clip(raw_sent, -1.0, 1.0))

    risk_hits = len(tokens & _EVENT_RISK_WORDS) + sum(1 for p in _NEG_PHRASES if p in lower)
    event_risk = float(np.clip(0.15 + 0.25 * risk_hits + (0.15 if neg > pos else 0.0), 0.0, 1.0))
    return round(sentiment, 3), round(event_risk, 3)


def _seed_documents(now_utc: pd.Timestamp) -> list[NewsDocument]:
    samples = [
        ("Bitcoin ETF flows stabilize ahead of US macro inflation and Fed rate commentary", "ChronoRisk Macro Desk", "https://finance.yahoo.com", now_utc - pd.Timedelta(hours=2)),
        ("Crypto derivatives open interest rises as intraday volatility compresses near EMA20", "ChronoRisk Crypto Desk", "https://www.coindesk.com", now_utc - pd.Timedelta(hours=4)),
        ("S&P 500 SPY traders watch Treasury yields and FOMC liquidity signals", "ChronoRisk Equities Desk", "https://finance.yahoo.com", now_utc - pd.Timedelta(hours=6)),
        ("Options expiry and leveraged liquidation clusters elevate short-term BTC tail risk", "ChronoRisk Derivatives Watch", "https://cointelegraph.com", now_utc - pd.Timedelta(hours=8)),
        ("FPT and VN-Index liquidity shifts as foreign investors monitor exchange rate and macro policy", "ChronoRisk VN Desk", "https://cafef.vn", now_utc - pd.Timedelta(hours=5)),
    ]
    docs: list[NewsDocument] = []
    for title, source, url, ts in samples:
        sent, risk = score_headline(title)
        docs.append(
            NewsDocument(
                title=title,
                source=source,
                url=url,
                published_utc=ts,
                sentiment_score=sent,
                event_risk_score=risk,
            )
        )
    return docs


class NewsRAGStore:
    """Fetches, caches, scores, and retrieves timestamped financial headlines via TF-IDF."""

    def __init__(
        self,
        cache_path: Path | None = None,
        ttl_seconds: int = 600,
        enable_network: bool = True,
    ) -> None:
        self.cache_path = cache_path
        self.ttl_seconds = ttl_seconds
        self.enable_network = enable_network
        self._docs: list[NewsDocument] = []
        self._last_refresh: float = 0.0
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None

    def _rebuild_index(self) -> None:
        if not self._docs:
            self._vectorizer = None
            self._doc_matrix = None
            return
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2))
            self._doc_matrix = vec.fit_transform([d.title for d in self._docs])
            self._vectorizer = vec
        except ValueError:
            self._vectorizer = None
            self._doc_matrix = None

    def add_documents(self, docs: list[NewsDocument]) -> None:
        """Append or replace in-memory news documents and precompute TF-IDF index."""
        self._docs = list(docs)
        self._last_refresh = time.monotonic()
        self._rebuild_index()

    def _parse_rss(self, source: str, xml_text: str) -> list[NewsDocument]:
        docs: list[NewsDocument] = []
        root = ET.fromstring(xml_text)
        for item in root.findall(".//item")[:15]:
            title_el = item.find("title")
            link_el = item.find("link")
            pub_el = item.find("pubDate")
            title = (title_el.text or "").strip() if title_el is not None else ""
            if not title:
                continue
            url = (link_el.text or "").strip() if link_el is not None else ""
            pub_ts = pd.Timestamp.now(tz="UTC")
            if pub_el is not None and pub_el.text:
                try:
                    dt = parsedate_to_datetime(pub_el.text.strip())
                    pub_ts = pd.Timestamp(dt).tz_convert("UTC") if dt.tzinfo else pd.Timestamp(dt, tz="UTC")
                except Exception:
                    pass
            sent, risk = score_headline(title)
            docs.append(
                NewsDocument(
                    title=title,
                    source=source,
                    url=url,
                    published_utc=pub_ts,
                    sentiment_score=sent,
                    event_risk_score=risk,
                )
            )
        return docs

    def _load_disk_cache(self) -> list[NewsDocument]:
        if self.cache_path is None or not self.cache_path.exists():
            return []
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return [
                NewsDocument(
                    title=row["title"],
                    source=row["source"],
                    url=row["url"],
                    published_utc=pd.Timestamp(row["published_utc"]),
                    sentiment_score=float(row["sentiment_score"]),
                    event_risk_score=float(row["event_risk_score"]),
                )
                for row in payload
            ]
        except Exception:
            return []

    def _save_disk_cache(self, docs: list[NewsDocument]) -> None:
        if self.cache_path is None or not docs:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = [
                {
                    "title": d.title,
                    "source": d.source,
                    "url": d.url,
                    "published_utc": d.published_utc.isoformat(),
                    "sentiment_score": d.sentiment_score,
                    "event_risk_score": d.event_risk_score,
                }
                for d in docs[:60]
            ]
            self.cache_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        except Exception:
            pass

    def refresh(self, force: bool = False) -> list[NewsDocument]:
        """Refresh news corpus from RSS feeds, falling back gracefully to disk/seed cache."""
        now_mono = time.monotonic()
        if not force and self._docs and (now_mono - self._last_refresh) < self.ttl_seconds:
            return self._docs

        fetched: list[NewsDocument] = []
        if self.enable_network:
            try:
                with httpx.Client(timeout=4.0, follow_redirects=True) as client:
                    for source, url in _RSS_FEEDS:
                        try:
                            resp = client.get(url)
                            if resp.status_code == 200 and resp.text:
                                fetched.extend(self._parse_rss(source, resp.text))
                        except Exception as exc:
                            logger.debug("RSS fetch failed for %s: %s", source, exc)
            except Exception as exc:
                logger.debug("News HTTP client error: %s", exc)

        if fetched:
            seen_titles: set[str] = set()
            deduped: list[NewsDocument] = []
            for doc in sorted(fetched, key=lambda d: d.published_utc, reverse=True):
                key = doc.title.lower()
                if key not in seen_titles:
                    seen_titles.add(key)
                    deduped.append(doc)
            self._docs = deduped
            self._save_disk_cache(deduped)
        elif not self._docs:
            disk_docs = self._load_disk_cache()
            self._docs = disk_docs if disk_docs else _seed_documents(pd.Timestamp.now(tz="UTC"))

        self._last_refresh = now_mono
        self._rebuild_index()
        return self._docs

    def retrieve(
        self,
        query: str,
        symbol: str,
        as_of_utc: pd.Timestamp | None = None,
        top_k: int = 3,
    ) -> list[NewsDocument]:
        """Retrieve Top-K causal headlines published at or before ``as_of_utc`` using cached TF-IDF."""
        corpus = self.refresh()
        if as_of_utc is not None:
            cutoff = pd.Timestamp(as_of_utc)
            cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
            eligible_idx = [i for i, d in enumerate(corpus) if d.published_utc <= cutoff]
        else:
            eligible_idx = list(range(len(corpus)))

        if not eligible_idx:
            return []

        sym_clean = symbol.upper().replace("/", " ").replace("-", " ")
        full_query = f"{sym_clean} {query}".strip()

        if self._vectorizer is not None and self._doc_matrix is not None:
            q_vec = self._vectorizer.transform([full_query])
            sims = (self._doc_matrix[eligible_idx] @ q_vec.T).toarray().ravel()
        else:
            sims = np.zeros(len(eligible_idx), dtype=np.float64)

        sym_tokens = [tok.lower() for tok in sym_clean.split() if len(tok) >= 3]
        if "BTC" in sym_clean:
            sym_tokens.extend(["bitcoin", "crypto"])
        elif "ETH" in sym_clean:
            sym_tokens.extend(["ethereum", "crypto"])
        elif "SOL" in sym_clean:
            sym_tokens.extend(["solana", "crypto"])
        elif "QQQ" in sym_clean:
            sym_tokens.extend(["nasdaq", "tech"])
        elif "SPY" in sym_clean:
            sym_tokens.extend(["s&p", "sp500", "equities", "fed"])
        elif "FPT" in sym_clean:
            sym_tokens.extend(["fpt", "vietnam", "vnindex", "vn-index"])

        ref_ts = (
            (pd.Timestamp(as_of_utc).tz_localize("UTC") if pd.Timestamp(as_of_utc).tzinfo is None else pd.Timestamp(as_of_utc).tz_convert("UTC"))
            if as_of_utc is not None
            else pd.Timestamp.now(tz="UTC")
        )
        half_life_h = 24.0 if "/" in symbol else 72.0

        scored: list[NewsDocument] = []
        for pos, orig_i in enumerate(eligible_idx):
            doc = corpus[orig_i]
            lower_title = doc.title.lower()
            boost = 0.25 if any(tok in lower_title for tok in sym_tokens) else 0.0
            age_hours = max(0.0, (ref_ts - doc.published_utc).total_seconds() / 3600.0)
            recency_factor = 0.5 + 0.5 * float(np.exp(-np.log(2.0) * age_hours / half_life_h))
            rel = round((float(sims[pos]) + boost) * recency_factor, 4)
            scored.append(
                NewsDocument(
                    title=doc.title,
                    source=doc.source,
                    url=doc.url,
                    published_utc=doc.published_utc,
                    sentiment_score=doc.sentiment_score,
                    event_risk_score=doc.event_risk_score,
                    relevance_score=rel,
                )
            )

        scored.sort(key=lambda d: (d.relevance_score, d.published_utc.value), reverse=True)
        return scored[:top_k]
