#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

import requests

API_BASE = "https://www.googleapis.com/youtube/v3"
DEFAULT_QUERIES = [
    "мигранты в россии",
    "миграция в россии",
    "нелегальные мигранты россия",
    "отношение к мигрантам в россии",
    "преступления мигрантов россия",
    "мигранты москва мнение",
]
DEFAULT_SEARCH_ORDERS = ["relevance", "date"]
DEFAULT_MAX_VIDEOS_PER_QUERY = 200
DEFAULT_MAX_COMMENTS_PER_VIDEO = 500
DEFAULT_DAILY_QUOTA_LIMIT = 10000
DEFAULT_QUOTA_RESERVE = 150
DEFAULT_SEARCH_QUOTA_SHARE = 0.35
DEFAULT_MAX_SEARCH_PAGES_PER_QUERY = 4
DEFAULT_MIN_NEW_UNIQUE_FOR_DEEP_PAGE = 5
DEFAULT_MAX_DUPLICATE_RATIO_FOR_DEEP_PAGE = 0.9
REQUEST_TIMEOUT = 30
API_QUOTA_COSTS = {
    "search": 100,
    "videos": 1,
    "commentThreads": 1,
}
SEARCH_BRANCH_LOG_JSONL = "search_branch_log.jsonl"
SEARCH_BRANCH_LOG_CSV = "search_branch_log.csv"
TIME_SLICE_MODES = ("none", "year", "quarter", "month")
QUERY_SYNONYM_PACKS = {
    "мигранты": [
        "иностранные граждане",
        "приезжие",
        "граждане снг",
    ],
    "нелегальные": [
        "нелегалы",
        "незаконная миграция",
    ],
    "рейд": [
        "проверка мигрантов",
        "полицейский рейд мигранты",
    ],
    "депортация": [
        "выдворение мигрантов",
        "депортация иностранцев",
    ],
    "патент": [
        "патент на работу мигрантам",
        "трудовой патент иностранцы",
    ],
    "школ": [
        "дети мигрантов школа",
        "школы дети иностранцев",
    ],
    "рынок труда": [
        "трудовые мигранты",
        "мигранты и работа",
    ],
}


class YouTubeApiError(RuntimeError):
    pass


class QuotaExceededError(YouTubeApiError):
    pass


@dataclass
class VideoRecord:
    video_id: str
    title: str
    channel_title: str
    published_at: str
    description: str
    queries: str
    comment_count: Optional[int]
    view_count: Optional[int]
    like_count: Optional[int]
    url: str


@dataclass(frozen=True)
class SearchTimeWindow:
    """Concrete published-after / published-before window for one search branch."""

    published_after: Optional[str]
    published_before: Optional[str]
    label: str


@dataclass(frozen=True)
class SearchBranch:
    """Search branch keyed by query variant, order, time window, and expansion source."""

    query: str
    normalized_query: str
    order: str
    time_window: SearchTimeWindow
    source: str
    depth: int = 0
    channel_id: Optional[str] = None
    base_query: Optional[str] = None

    @property
    def branch_key(self) -> Tuple[Optional[str], ...]:
        return (
            self.normalized_query,
            self.order,
            self.time_window.published_after,
            self.time_window.published_before,
            self.source,
            self.channel_id,
        )


@dataclass
class SearchPageMetrics:
    """Per-page productivity metrics for adaptive pagination decisions."""

    results_count: int
    new_unique_count: int
    duplicate_count: int
    duplicate_ratio: float
    relevant_count_after_filter: int


@dataclass
class CommentCursor:
    video: VideoRecord
    downloaded_count: int = 0
    page_token: Optional[str] = None
    page_requests: int = 0
    exhausted: bool = False
    replay_pages_remaining: int = 0
    terminal_reason: str = ""


@dataclass
class QuotaTracker:
    daily_limit: int = DEFAULT_DAILY_QUOTA_LIMIT
    reserve: int = DEFAULT_QUOTA_RESERVE
    units_used: int = 0
    endpoint_units: Dict[str, int] = field(default_factory=dict)
    endpoint_requests: Dict[str, int] = field(default_factory=dict)

    @property
    def usable_limit(self) -> int:
        return max(self.daily_limit - self.reserve, 0)

    def remaining_total(self) -> int:
        return max(self.daily_limit - self.units_used, 0)

    def remaining_usable(self) -> int:
        return max(self.usable_limit - self.units_used, 0)

    def can_afford(self, endpoint: str) -> bool:
        return self.remaining_usable() >= API_QUOTA_COSTS.get(endpoint, 1)

    def ensure_capacity(self, endpoint: str) -> None:
        cost = API_QUOTA_COSTS.get(endpoint, 1)
        if self.units_used + cost > self.usable_limit:
            raise YouTubeApiError(
                f"Оценочный лимит квоты исчерпан: нужно {cost}, осталось "
                f"{self.remaining_usable()} до резервного порога."
            )

    def register(self, endpoint: str) -> None:
        cost = API_QUOTA_COSTS.get(endpoint, 1)
        self.units_used += cost
        self.endpoint_units[endpoint] = self.endpoint_units.get(endpoint, 0) + cost
        self.endpoint_requests[endpoint] = self.endpoint_requests.get(endpoint, 0) + 1

    def as_dict(self) -> Dict[str, object]:
        return {
            "daily_limit": self.daily_limit,
            "reserve": self.reserve,
            "usable_limit": self.usable_limit,
            "units_used_estimate": self.units_used,
            "units_remaining_estimate": self.remaining_total(),
            "units_remaining_before_reserve_estimate": self.remaining_usable(),
            "endpoint_units_estimate": self.endpoint_units,
            "endpoint_request_count": self.endpoint_requests,
            "cost_reference": API_QUOTA_COSTS,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Собирает YouTube-комментарии по тематике миграции в России."
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("YOUTUBE_API_KEY"),
        help="YouTube Data API key. По умолчанию берется из YOUTUBE_API_KEY.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Поисковый запрос. Можно указать несколько раз.",
    )
    parser.add_argument(
        "--query-file",
        default=None,
        help="Файл со списком запросов, по одному на строку.",
    )
    parser.add_argument(
        "--published-after",
        default=None,
        help="Ограничение по дате публикации роликов в формате ISO 8601.",
    )
    parser.add_argument(
        "--published-before",
        default=None,
        help="Верхняя граница публикации роликов в формате ISO 8601.",
    )
    parser.add_argument(
        "--region-code",
        default="RU",
        help="Код региона для поиска видео. По умолчанию RU.",
    )
    parser.add_argument(
        "--relevance-language",
        default="ru",
        help="Язык релевантности в поиске. По умолчанию ru.",
    )
    parser.add_argument(
        "--search-order",
        action="append",
        dest="search_orders",
        choices=["date", "rating", "relevance", "title", "videoCount", "viewCount"],
        help="Порядок поиска. Можно указать несколько раз. По умолчанию relevance и date.",
    )
    parser.add_argument(
        "--max-videos-per-query",
        type=int,
        default=DEFAULT_MAX_VIDEOS_PER_QUERY,
        help="Максимум уникальных видео на один запрос.",
    )
    parser.add_argument(
        "--max-search-pages-per-query",
        type=int,
        default=DEFAULT_MAX_SEARCH_PAGES_PER_QUERY,
        help="Максимум страниц search.list на комбинацию запрос+order.",
    )
    parser.add_argument(
        "--max-comments-per-video",
        type=int,
        default=DEFAULT_MAX_COMMENTS_PER_VIDEO,
        help="Максимум комментариев верхнего уровня на видео.",
    )
    parser.add_argument(
        "--comment-order",
        choices=["relevance", "time"],
        default="time",
        help="Порядок скачивания комментариев. По умолчанию time.",
    )
    parser.add_argument(
        "--include-replies",
        action="store_true",
        help="Сохранять ответы на комментарии, если они есть в выдаче API.",
    )
    parser.add_argument(
        "--skip-comments",
        action="store_true",
        help="Не скачивать комментарии вообще. Полезно для поисковых волн новых видео.",
    )
    parser.add_argument(
        "--search-quota-share",
        type=float,
        default=DEFAULT_SEARCH_QUOTA_SHARE,
        help="Доля доступной квоты, которую можно потратить на поиск видео.",
    )
    parser.add_argument(
        "--min-new-unique-for-deep-page",
        type=int,
        default=DEFAULT_MIN_NEW_UNIQUE_FOR_DEEP_PAGE,
        help="Минимум новых уникальных видео на странице, чтобы идти глубже по branch.",
    )
    parser.add_argument(
        "--max-duplicate-ratio-for-deep-page",
        type=float,
        default=DEFAULT_MAX_DUPLICATE_RATIO_FOR_DEEP_PAGE,
        help="Максимальная доля дублей на странице, при которой branch еще стоит углублять.",
    )
    parser.add_argument(
        "--time-slice-mode",
        choices=TIME_SLICE_MODES,
        default="none",
        help="Разбивать общий time window на куски: none, year, quarter, month.",
    )
    parser.add_argument(
        "--enable-query-expansion",
        dest="enable_query_expansion",
        action="store_true",
        help="Включить adaptive expansion по order/time/query variants.",
    )
    parser.add_argument(
        "--disable-query-expansion",
        dest="enable_query_expansion",
        action="store_false",
        help="Выключить adaptive expansion и оставить только seed branches.",
    )
    parser.set_defaults(enable_query_expansion=True)
    parser.add_argument(
        "--enable-channel-expansion",
        action="store_true",
        help="Пробовать branch expansion по channelId найденных видео.",
    )
    parser.add_argument(
        "--dry-run-search-plan",
        action="store_true",
        help="Построить и вывести search plan без запросов к YouTube API.",
    )
    parser.add_argument(
        "--daily-quota-limit",
        type=int,
        default=DEFAULT_DAILY_QUOTA_LIMIT,
        help="Оценочный дневной лимит квоты YouTube API. По умолчанию 10000.",
    )
    parser.add_argument(
        "--quota-reserve",
        type=int,
        default=DEFAULT_QUOTA_RESERVE,
        help="Сколько units оставить в резерве и не тратить.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Пауза между API-запросами в секундах.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Папка для итоговых CSV/JSON-файлов.",
    )
    parser.add_argument(
        "--resume-from-dir",
        default=None,
        help="Продолжить сбор из существующей папки output.",
    )
    parser.add_argument(
        "--exclude-video-ids-file",
        default=None,
        help="Файл со списком video_id для исключения, по одному на строку.",
    )
    parser.add_argument(
        "--exclude-known-videos-from",
        action="append",
        dest="exclude_known_videos_from",
        help="Папка output, из которой нужно исключить уже известные video_id. Можно указать несколько раз.",
    )
    return parser.parse_args()


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "youtube-migration-parser/2.0",
        }
    )
    return session


def load_queries(args: argparse.Namespace) -> List[str]:
    queries: List[str] = []
    if args.query_file:
        query_path = Path(args.query_file)
        if not query_path.exists():
            raise FileNotFoundError(f"Файл с запросами не найден: {query_path}")
        with query_path.open("r", encoding="utf-8") as file:
            for line in file:
                query = line.strip()
                if query:
                    queries.append(query)

    if args.queries:
        queries.extend(args.queries)

    if not queries:
        queries = list(DEFAULT_QUERIES)

    # Сохраняем порядок и убираем повторы.
    return list(dict.fromkeys(queries))


def load_video_id_set(file_path: Optional[str]) -> set[str]:
    if not file_path:
        return set()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл со списком video_id не найден: {path}")
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            value = line.strip()
            if value and not value.startswith("#"):
                ids.add(value)
    return ids


def load_video_ids_from_output_dir(directory: str) -> set[str]:
    path = Path(directory) / "youtube_videos.csv"
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл со старыми видео: {path}")
    ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            video_id = str(row.get("video_id", "")).strip()
            if video_id:
                ids.add(video_id)
    return ids


def load_excluded_video_ids(args: argparse.Namespace) -> set[str]:
    excluded = set(load_video_id_set(args.exclude_video_ids_file))
    for directory in args.exclude_known_videos_from or []:
        excluded.update(load_video_ids_from_output_dir(directory))
    return excluded


def api_get(
    session: requests.Session,
    api_key: str,
    endpoint: str,
    params: Dict[str, object],
    quota_tracker: QuotaTracker,
    sleep_seconds: float = 0.0,
) -> Dict[str, object]:
    quota_tracker.ensure_capacity(endpoint)
    response = session.get(
        f"{API_BASE}/{endpoint}",
        params={**params, "key": api_key},
        timeout=REQUEST_TIMEOUT,
    )
    quota_tracker.register(endpoint)
    if sleep_seconds:
        time.sleep(sleep_seconds)
    if not response.ok:
        try:
            payload = response.json()
        except ValueError:
            payload = response.text
        if isinstance(payload, dict):
            errors = payload.get("error", {}).get("errors", [])
            reasons = {str(item.get("reason", "")) for item in errors if isinstance(item, dict)}
            if "quotaExceeded" in reasons:
                raise QuotaExceededError(f"API error for {endpoint}: {payload}")
        raise YouTubeApiError(f"API error for {endpoint}: {payload}")
    return response.json()


def chunked(values: List[str], size: int) -> Iterator[List[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def parse_int(value: object) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_query(text: str) -> str:
    """Normalize query text so branch dedupe does not depend on whitespace/case noise."""

    return normalize_whitespace(text.lower())


def parse_iso8601(value: Optional[str], *, end_of_day: bool = False) -> datetime:
    """Parse ISO-8601 timestamps used by the YouTube API into UTC datetimes."""

    if value:
        normalized = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    fallback = datetime(2005, 1, 1, tzinfo=timezone.utc)
    if end_of_day:
        return datetime.now(timezone.utc)
    return fallback


def format_iso8601(value: datetime) -> str:
    """Format UTC datetime in the exact timestamp shape accepted by YouTube API."""

    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slice_time_window(
    published_after: Optional[str],
    published_before: Optional[str],
    mode: str,
) -> List[SearchTimeWindow]:
    """Split a broad published range into deterministic time slices."""

    start = parse_iso8601(published_after)
    end = parse_iso8601(published_before, end_of_day=True)
    if start > end:
        start, end = end, start
    if mode == "none":
        label = f"{format_iso8601(start)}..{format_iso8601(end)}"
        return [SearchTimeWindow(published_after=published_after, published_before=published_before, label=label)]

    windows: List[SearchTimeWindow] = []
    cursor = start
    while cursor <= end:
        if mode == "year":
            next_cursor = datetime(cursor.year + 1, 1, 1, tzinfo=timezone.utc)
            label = f"{cursor.year}"
        elif mode == "quarter":
            quarter = ((cursor.month - 1) // 3) + 1
            next_month = (quarter * 3) + 1
            next_year = cursor.year + (1 if next_month == 13 else 0)
            next_month = 1 if next_month == 13 else next_month
            next_cursor = datetime(next_year, next_month, 1, tzinfo=timezone.utc)
            label = f"{cursor.year}-Q{quarter}"
        elif mode == "month":
            next_year = cursor.year + (1 if cursor.month == 12 else 0)
            next_month = 1 if cursor.month == 12 else cursor.month + 1
            next_cursor = datetime(next_year, next_month, 1, tzinfo=timezone.utc)
            label = f"{cursor.year}-{cursor.month:02d}"
        else:
            raise ValueError(f"Unsupported time slice mode: {mode}")

        slice_end = min(next_cursor - timedelta(seconds=1), end)
        windows.append(
            SearchTimeWindow(
                published_after=format_iso8601(cursor),
                published_before=format_iso8601(slice_end),
                label=label,
            )
        )
        cursor = next_cursor
    return windows


def compute_page_productivity_stats(
    video_ids: List[str],
    excluded_video_ids: set[str],
    branch_seen_video_ids: set[str],
) -> SearchPageMetrics:
    """Compute productivity stats for one search page before mutating branch state."""

    results_count = len(video_ids)
    relevant_count_after_filter = sum(1 for video_id in video_ids if video_id not in excluded_video_ids)
    new_unique_count = 0
    duplicate_count = 0
    seen_on_page: set[str] = set()
    for video_id in video_ids:
        if video_id in excluded_video_ids:
            duplicate_count += 1
            continue
        if video_id in branch_seen_video_ids or video_id in seen_on_page:
            duplicate_count += 1
            continue
        seen_on_page.add(video_id)
        new_unique_count += 1
    duplicate_ratio = (duplicate_count / results_count) if results_count else 0.0
    return SearchPageMetrics(
        results_count=results_count,
        new_unique_count=new_unique_count,
        duplicate_count=duplicate_count,
        duplicate_ratio=round(duplicate_ratio, 4),
        relevant_count_after_filter=relevant_count_after_filter,
    )


def should_continue_pagination(
    page: int,
    metrics: SearchPageMetrics,
    min_new_unique_for_deep_page: int,
    max_duplicate_ratio_for_deep_page: float,
) -> Tuple[bool, str]:
    """Decide whether the current branch should request another page."""

    if metrics.results_count == 0:
        return False, "no_results"
    if page == 1 and metrics.new_unique_count == 0:
        return False, "page1_zero_new_unique"
    if (
        page == 1
        and metrics.new_unique_count <= 2
        and metrics.duplicate_ratio >= max_duplicate_ratio_for_deep_page
    ):
        return False, "page1_low_new_unique_high_duplicate_ratio"
    if page == 1 and metrics.new_unique_count >= min_new_unique_for_deep_page:
        return True, "page1_productive"
    if page == 1:
        return False, "page1_not_productive_enough"
    if metrics.new_unique_count < min_new_unique_for_deep_page:
        return False, "pageN_low_productivity"
    if metrics.duplicate_ratio > max_duplicate_ratio_for_deep_page:
        return False, "pageN_high_duplicate_ratio"
    return True, "pageN_productive"


def build_query_variants(query: str) -> List[Tuple[str, str]]:
    """Generate lexical variants for adaptive expansion while keeping source labels stable."""

    variants: List[Tuple[str, str]] = [(query, "seed")]
    normalized = normalize_query(query)
    for key, alternatives in QUERY_SYNONYM_PACKS.items():
        if key in normalized:
            for alternative in alternatives:
                variant = normalize_whitespace(re.sub(key, alternative, normalized, count=1))
                if variant and variant != normalized:
                    variants.append((variant, f"synonym:{key}"))
    seen: set[str] = set()
    unique_variants: List[Tuple[str, str]] = []
    for variant, source in variants:
        normalized_variant = normalize_query(variant)
        if normalized_variant in seen:
            continue
        seen.add(normalized_variant)
        unique_variants.append((variant, source))
    return unique_variants


def build_initial_search_branches(
    queries: List[str],
    search_orders: List[str],
    time_windows: List[SearchTimeWindow],
) -> List[SearchBranch]:
    """Build deterministic seed branches for search execution or dry-run planning."""

    branches: List[SearchBranch] = []
    seen: set[Tuple[Optional[str], ...]] = set()
    for query in queries:
        for order in search_orders:
            for window in time_windows:
                branch = SearchBranch(
                    query=query,
                    normalized_query=normalize_query(query),
                    order=order,
                    time_window=window,
                    source="seed",
                    depth=0,
                    base_query=query,
                )
                if branch.branch_key in seen:
                    continue
                seen.add(branch.branch_key)
                branches.append(branch)
    return branches


def build_search_plan(
    queries: List[str],
    search_orders: List[str],
    published_after: Optional[str],
    published_before: Optional[str],
    time_slice_mode: str,
) -> List[SearchBranch]:
    """Build a deterministic search plan without performing any API calls."""

    windows = slice_time_window(published_after, published_before, time_slice_mode)
    return build_initial_search_branches(queries, search_orders, windows)


def append_search_branch_logs(output_dir: Path, rows: List[Dict[str, object]]) -> None:
    """Persist structured per-branch page logs in JSONL and CSV formats."""

    jsonl_path = output_dir / SEARCH_BRANCH_LOG_JSONL
    csv_path = output_dir / SEARCH_BRANCH_LOG_CSV
    csv_fields = [
        "query",
        "normalized_query",
        "order",
        "published_after",
        "published_before",
        "page",
        "results_count",
        "new_unique_count",
        "duplicate_count",
        "duplicate_ratio",
        "relevant_count_after_filter",
        "stopped_reason",
        "elapsed_time",
        "quota_estimate",
        "branch_source",
        "branch_depth",
        "channel_id",
        "continued_to_next_page",
    ]
    with jsonl_path.open("w", encoding="utf-8") as jsonl_file:
        for row in rows:
            jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)


def next_time_slice_mode(current_mode: str) -> Optional[str]:
    """Return the next narrower slicing mode, if any."""

    order = {"none": "year", "year": "quarter", "quarter": "month", "month": None}
    return order[current_mode]


def build_branch_expansions(
    branch: SearchBranch,
    search_orders: List[str],
    time_slice_mode: str,
    enable_channel_expansion: bool,
    discovered_channel_ids: List[str],
) -> List[SearchBranch]:
    """Create follow-up branches when a branch dies early."""

    expansions: List[SearchBranch] = []
    for order in search_orders:
        if order == branch.order:
            continue
        expansions.append(
            SearchBranch(
                query=branch.query,
                normalized_query=branch.normalized_query,
                order=order,
                time_window=branch.time_window,
                source="order_expansion",
                depth=branch.depth + 1,
                base_query=branch.base_query or branch.query,
            )
        )

    next_mode = next_time_slice_mode(time_slice_mode)
    if next_mode and branch.time_window.published_after and branch.time_window.published_before:
        for window in slice_time_window(
            branch.time_window.published_after,
            branch.time_window.published_before,
            next_mode,
        ):
            if (
                window.published_after == branch.time_window.published_after
                and window.published_before == branch.time_window.published_before
            ):
                continue
            expansions.append(
                SearchBranch(
                    query=branch.query,
                    normalized_query=branch.normalized_query,
                    order=branch.order,
                    time_window=window,
                    source=f"time_expansion:{next_mode}",
                    depth=branch.depth + 1,
                    base_query=branch.base_query or branch.query,
                )
            )

    for variant, source in build_query_variants(branch.base_query or branch.query):
        normalized_variant = normalize_query(variant)
        if normalized_variant == branch.normalized_query:
            continue
        expansions.append(
            SearchBranch(
                query=variant,
                normalized_query=normalized_variant,
                order=branch.order,
                time_window=branch.time_window,
                source=source,
                depth=branch.depth + 1,
                base_query=branch.base_query or branch.query,
            )
        )

    if enable_channel_expansion:
        for channel_id in discovered_channel_ids:
            expansions.append(
                SearchBranch(
                    query=branch.query,
                    normalized_query=branch.normalized_query,
                    order=branch.order,
                    time_window=branch.time_window,
                    source="channel_expansion",
                    depth=branch.depth + 1,
                    channel_id=channel_id,
                    base_query=branch.base_query or branch.query,
                )
            )

    return expansions


def search_videos_page(
    session: requests.Session,
    api_key: str,
    branch: SearchBranch,
    page_token: Optional[str],
    region_code: str,
    relevance_language: str,
    quota_tracker: QuotaTracker,
    sleep_seconds: float,
) -> Dict[str, object]:
    params: Dict[str, object] = {
        "part": "snippet",
        "q": branch.query,
        "type": "video",
        "maxResults": 50,
        "order": branch.order,
        "regionCode": region_code,
        "relevanceLanguage": relevance_language,
    }
    if page_token:
        params["pageToken"] = page_token
    if branch.time_window.published_after:
        params["publishedAfter"] = branch.time_window.published_after
    if branch.time_window.published_before:
        params["publishedBefore"] = branch.time_window.published_before
    if branch.channel_id:
        params["channelId"] = branch.channel_id

    payload = api_get(session, api_key, "search", params, quota_tracker, sleep_seconds)
    items = payload.get("items", [])
    return {
        "video_ids": [item.get("id", {}).get("videoId") for item in items if item.get("id", {}).get("videoId")],
        "items": items,
        "next_page_token": payload.get("nextPageToken"),
    }


def fetch_video_details(
    session: requests.Session,
    api_key: str,
    video_ids: List[str],
    query_map: Dict[str, List[str]],
    quota_tracker: QuotaTracker,
    sleep_seconds: float,
) -> Tuple[List[VideoRecord], bool]:
    videos: List[VideoRecord] = []
    quota_exceeded = False
    for group in chunked(video_ids, 50):
        try:
            payload = api_get(
                session,
                api_key,
                "videos",
                {
                    "part": "snippet,statistics",
                    "id": ",".join(group),
                    "maxResults": len(group),
                },
                quota_tracker,
                sleep_seconds,
            )
        except QuotaExceededError:
            quota_exceeded = True
            break
        for item in payload.get("items", []):
            snippet = item.get("snippet", {})
            statistics = item.get("statistics", {})
            videos.append(
                VideoRecord(
                    video_id=item["id"],
                    title=snippet.get("title", ""),
                    channel_title=snippet.get("channelTitle", ""),
                    published_at=snippet.get("publishedAt", ""),
                    description=snippet.get("description", ""),
                    queries=" | ".join(query_map.get(item["id"], [])),
                    comment_count=parse_int(statistics.get("commentCount")),
                    view_count=parse_int(statistics.get("viewCount")),
                    like_count=parse_int(statistics.get("likeCount")),
                    url=f"https://www.youtube.com/watch?v={item['id']}",
                )
            )
    return videos, quota_exceeded


def fetch_comment_threads_page(
    session: requests.Session,
    api_key: str,
    cursor: CommentCursor,
    comment_order: str,
    include_replies: bool,
    per_video_limit: int,
    quota_tracker: QuotaTracker,
    sleep_seconds: float,
) -> Dict[str, object]:
    remaining_for_video = per_video_limit - cursor.downloaded_count
    if remaining_for_video <= 0:
        return {
            "rows": [],
            "next_page_token": None,
            "exhausted": True,
            "terminal_reason": "hit_run_limit",
        }

    params: Dict[str, object] = {
        "part": "snippet,replies",
        "videoId": cursor.video.video_id,
        "maxResults": min(100, remaining_for_video),
        "order": comment_order,
        "textFormat": "plainText",
    }
    if cursor.page_token:
        params["pageToken"] = cursor.page_token

    try:
        payload = api_get(
            session,
            api_key,
            "commentThreads",
            params,
            quota_tracker,
            sleep_seconds,
        )
    except YouTubeApiError as exc:
        error_text = str(exc)
        if "commentsDisabled" in error_text:
            return {
                "rows": [],
                "next_page_token": None,
                "exhausted": True,
                "terminal_reason": "comments_disabled",
            }
        if "videoNotFound" in error_text:
            return {
                "rows": [],
                "next_page_token": None,
                "exhausted": True,
                "terminal_reason": "video_not_found",
            }
        raise

    rows: List[Dict[str, object]] = []
    items = payload.get("items", [])
    for item in items:
        if len(rows) >= remaining_for_video:
            break
        thread_id = item.get("id", "")
        top_level_comment = item.get("snippet", {}).get("topLevelComment", {})
        top_comment = top_level_comment.get("snippet", {})
        if top_comment:
            rows.append(
                build_comment_row(
                    video=cursor.video,
                    thread_id=thread_id,
                    snippet=top_comment,
                    comment_id=str(top_level_comment.get("id", "")),
                    parent_author=None,
                    is_reply=False,
                )
            )

        if include_replies:
            for reply in item.get("replies", {}).get("comments", []):
                if len(rows) >= remaining_for_video:
                    break
                reply_snippet = reply.get("snippet", {})
                if reply_snippet:
                    rows.append(
                        build_comment_row(
                            video=cursor.video,
                            thread_id=thread_id,
                            snippet=reply_snippet,
                            comment_id=str(reply.get("id", "")),
                            parent_author=top_comment.get("authorDisplayName"),
                            is_reply=True,
                        )
                    )

    next_page_token = payload.get("nextPageToken")
    return {
        "rows": rows[:remaining_for_video],
        "next_page_token": next_page_token,
        "exhausted": not next_page_token or not items or len(rows) == 0,
        "terminal_reason": "comments_exhausted" if (not next_page_token or not items or len(rows) == 0) else "",
    }


def build_comment_row(
    video: VideoRecord,
    thread_id: str,
    snippet: Dict[str, object],
    comment_id: str,
    parent_author: Optional[str],
    is_reply: bool,
) -> Dict[str, object]:
    text = normalize_whitespace(str(snippet.get("textDisplay", "")))
    return {
        "video_id": video.video_id,
        "video_url": video.url,
        "video_title": video.title,
        "video_channel": video.channel_title,
        "video_published_at": video.published_at,
        "video_queries": video.queries,
        "thread_id": thread_id,
        "comment_id": comment_id,
        "published_at": snippet.get("publishedAt", ""),
        "updated_at": snippet.get("updatedAt", ""),
        "author_name": snippet.get("authorDisplayName", ""),
        "author_channel_url": snippet.get("authorChannelUrl", ""),
        "author_channel_id": (snippet.get("authorChannelId", {}) or {}).get("value", ""),
        "parent_author_name": parent_author or "",
        "is_reply": is_reply,
        "like_count": parse_int(snippet.get("likeCount")),
        "text": text,
        "text_length": len(text),
    }


def summarise(
    comments: List[Dict[str, object]],
    videos: List[VideoRecord],
    query_stats: Dict[str, Dict[str, int]],
    video_comment_stats: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    top_videos = sorted(
        videos,
        key=lambda video: (video.comment_count or 0, video.view_count or 0),
        reverse=True,
    )[:10]
    terminal_reason_counts: Dict[str, int] = {}
    if video_comment_stats:
        for row in video_comment_stats:
            reason = str(row.get("terminal_reason", "")).strip() or "unfinished"
            terminal_reason_counts[reason] = terminal_reason_counts.get(reason, 0) + 1

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "video_count": len(videos),
        "comment_count": len(comments),
        "query_stats": query_stats,
        "video_terminal_reason_counts": terminal_reason_counts,
        "top_videos": [
            {
                "video_id": video.video_id,
                "title": video.title,
                "channel_title": video.channel_title,
                "published_at": video.published_at,
                "comment_count": video.comment_count,
                "view_count": video.view_count,
                "queries": video.queries,
                "url": video.url,
            }
            for video in top_videos
        ],
    }


def ensure_output_dir(output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_comments_csv(output_dir: Path, comments: List[Dict[str, object]]) -> Path:
    destination = output_dir / "youtube_comments.csv"
    fieldnames = [
        "video_id",
        "video_url",
        "video_title",
        "video_channel",
        "video_published_at",
        "video_queries",
        "thread_id",
        "comment_id",
        "published_at",
        "updated_at",
        "author_name",
        "author_channel_url",
        "author_channel_id",
        "parent_author_name",
        "is_reply",
        "like_count",
        "text",
        "text_length",
    ]
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comments)
    return destination


def write_videos_csv(output_dir: Path, videos: List[VideoRecord]) -> Path:
    destination = output_dir / "youtube_videos.csv"
    fieldnames = [
        "video_id",
        "title",
        "channel_title",
        "published_at",
        "description",
        "queries",
        "comment_count",
        "view_count",
        "like_count",
        "url",
    ]
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for video in videos:
            writer.writerow(asdict(video))
    return destination


def write_video_stats_csv(output_dir: Path, rows: List[Dict[str, object]]) -> Path:
    destination = output_dir / "video_comment_stats.csv"
    fieldnames = [
        "video_id",
        "video_url",
        "video_title",
        "video_channel",
        "video_published_at",
        "video_queries",
        "api_reported_comment_count",
        "max_comments_requested",
        "estimated_downloadable_in_run",
        "downloaded_comment_count",
        "comment_page_requests",
        "terminal_reason",
        "download_coverage_vs_api_reported",
        "download_coverage_vs_run_limit",
    ]
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def write_summary_json(output_dir: Path, summary: Dict[str, object]) -> Path:
    destination = output_dir / "summary.json"
    with destination.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return destination


def write_resume_state_json(output_dir: Path, state: Dict[str, object]) -> Path:
    destination = output_dir / "resume_state.json"
    with destination.open("w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, indent=2)
    return destination


def print_progress(message: str) -> None:
    print(message, file=sys.stderr)


def build_video_comment_stats(
    video: VideoRecord,
    downloaded_count: int,
    page_requests: int,
    max_comments: int,
    terminal_reason: str,
) -> Dict[str, object]:
    reported_total = video.comment_count or 0
    estimated_downloadable = min(reported_total, max_comments) if reported_total else 0
    return {
        "video_id": video.video_id,
        "video_url": video.url,
        "video_title": video.title,
        "video_channel": video.channel_title,
        "video_published_at": video.published_at,
        "video_queries": video.queries,
        "api_reported_comment_count": reported_total,
        "max_comments_requested": max_comments,
        "estimated_downloadable_in_run": estimated_downloadable,
        "downloaded_comment_count": downloaded_count,
        "comment_page_requests": page_requests,
        "terminal_reason": terminal_reason,
        "download_coverage_vs_api_reported": (
            round(downloaded_count / reported_total, 4) if reported_total else 0.0
        ),
        "download_coverage_vs_run_limit": (
            round(downloaded_count / estimated_downloadable, 4)
            if estimated_downloadable
            else 0.0
        ),
    }


def build_empty_comment_result(videos: List[VideoRecord], max_comments_per_video: int) -> Dict[str, object]:
    cursors = [CommentCursor(video=video) for video in videos if (video.comment_count or 0) > 0]
    stats_rows = [
        build_video_comment_stats(
            video=video,
            downloaded_count=0,
            page_requests=0,
            max_comments=max_comments_per_video,
            terminal_reason="",
        )
        for video in videos
    ]
    return {
        "comments": [],
        "video_comment_stats": stats_rows,
        "rounds": 0,
        "cursors": cursors,
        "quota_exceeded": False,
    }


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_videos_from_csv(path: Path) -> List[VideoRecord]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    videos: List[VideoRecord] = []
    for row in rows:
        videos.append(
            VideoRecord(
                video_id=row["video_id"],
                title=row.get("title", ""),
                channel_title=row.get("channel_title", ""),
                published_at=row.get("published_at", ""),
                description=row.get("description", ""),
                queries=row.get("queries", ""),
                comment_count=parse_int(row.get("comment_count")),
                view_count=parse_int(row.get("view_count")),
                like_count=parse_int(row.get("like_count")),
                url=row.get("url", f"https://www.youtube.com/watch?v={row['video_id']}"),
            )
        )
    return videos


def load_existing_comment_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            comment_id = row.get("comment_id", "")
            if comment_id:
                ids.add(comment_id)
    return ids


def load_existing_comments(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def filter_videos(videos: List[VideoRecord], excluded_video_ids: set[str]) -> List[VideoRecord]:
    if not excluded_video_ids:
        return videos
    return [video for video in videos if video.video_id not in excluded_video_ids]


def filter_comment_rows(rows: List[Dict[str, object]], excluded_video_ids: set[str]) -> List[Dict[str, object]]:
    if not excluded_video_ids:
        return rows
    return [row for row in rows if str(row.get("video_id", "")) not in excluded_video_ids]


def load_resume_inputs(
    resume_dir: Path,
    max_comments_per_video: int,
    excluded_video_ids: set[str],
) -> Dict[str, object]:
    videos_path = resume_dir / "youtube_videos.csv"
    stats_path = resume_dir / "video_comment_stats.csv"
    comments_path = resume_dir / "youtube_comments.csv"
    state_path = resume_dir / "resume_state.json"
    if not videos_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            f"Для resume нужны {videos_path.name} и {stats_path.name} в {resume_dir}."
        )

    videos = filter_videos(load_videos_from_csv(videos_path), excluded_video_ids)
    stats_rows = list(csv.DictReader(stats_path.open(encoding="utf-8")))
    stats_by_video = {
        row["video_id"]: row
        for row in stats_rows
        if row["video_id"] not in excluded_video_ids
    }
    comment_ids = {
        comment_id
        for comment_id in load_existing_comment_ids(comments_path)
    }

    state_by_video: Dict[str, Dict[str, object]] = {}
    if state_path.exists():
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        for row in payload.get("videos", []):
            video_id = str(row.get("video_id", ""))
            if video_id not in excluded_video_ids:
                state_by_video[video_id] = row

    cursors: List[CommentCursor] = []
    for video in videos:
        stats = stats_by_video.get(video.video_id, {})
        downloaded_count = parse_int(stats.get("downloaded_comment_count")) or 0
        page_requests = parse_int(stats.get("comment_page_requests")) or 0
        state_row = state_by_video.get(video.video_id, {})
        next_page_token = state_row.get("next_page_token")
        exhausted = parse_bool(state_row.get("exhausted", False))
        replay_pages_remaining = 0
        terminal_reason = str(state_row.get("terminal_reason", ""))

        # Если в прошлом запуске мы остановились только из-за нашего лимита,
        # а сейчас лимит подняли, нужно снова открыть видео для догрузки.
        if terminal_reason == "hit_run_limit" and downloaded_count < max_comments_per_video:
            exhausted = False
            terminal_reason = ""

        if not state_row and downloaded_count > 0 and downloaded_count < max_comments_per_video:
            replay_pages_remaining = page_requests
            next_page_token = None

        if downloaded_count >= max_comments_per_video:
            exhausted = True
            terminal_reason = "hit_run_limit"

        cursors.append(
            CommentCursor(
                video=video,
                downloaded_count=downloaded_count,
                page_token=str(next_page_token) if next_page_token else None,
                page_requests=page_requests,
                exhausted=exhausted,
                replay_pages_remaining=replay_pages_remaining,
                terminal_reason=terminal_reason,
            )
        )

    return {
        "videos": videos,
        "cursors": cursors,
        "existing_comment_ids": comment_ids,
        "has_resume_state": state_path.exists(),
        "resume_dir": resume_dir,
    }


def save_comments_csv(output_dir: Path, comments: List[Dict[str, object]]) -> Path:
    return write_comments_csv(output_dir, comments)


def save_full_state(
    output_dir: Path,
    summary: Dict[str, object],
    videos: List[VideoRecord],
    comments: List[Dict[str, object]],
    video_comment_stats: List[Dict[str, object]],
    cursors: List[CommentCursor],
) -> Dict[str, Path]:
    videos_path = write_videos_csv(output_dir, videos)
    comments_path = save_comments_csv(output_dir, comments)
    stats_path = write_video_stats_csv(output_dir, video_comment_stats)
    summary_path = write_summary_json(output_dir, summary)
    resume_state_path = write_resume_state_json(
        output_dir,
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "videos": [
                {
                    "video_id": cursor.video.video_id,
                    "downloaded_count": cursor.downloaded_count,
                    "page_requests": cursor.page_requests,
                    "next_page_token": cursor.page_token,
                    "exhausted": cursor.exhausted,
                    "terminal_reason": cursor.terminal_reason,
                }
                for cursor in cursors
            ],
        },
    )
    return {
        "videos_path": videos_path,
        "comments_path": comments_path,
        "stats_path": stats_path,
        "summary_path": summary_path,
        "resume_state_path": resume_state_path,
    }


def search_budget_limit(quota_tracker: QuotaTracker, share: float, query_count: int) -> int:
    usable_limit = quota_tracker.usable_limit
    share = min(max(share, 0.05), 0.95)
    share_budget = int(usable_limit * share)
    minimum_budget = min(query_count * API_QUOTA_COSTS["search"], usable_limit)
    return min(max(share_budget, minimum_budget), usable_limit)


def collect_video_ids(
    session: requests.Session,
    api_key: str,
    queries: List[str],
    search_orders: List[str],
    max_videos_per_query: int,
    max_search_pages_per_query: int,
    region_code: str,
    relevance_language: str,
    published_after: Optional[str],
    published_before: Optional[str],
    quota_tracker: QuotaTracker,
    search_quota_share: float,
    sleep_seconds: float,
    excluded_video_ids: set[str],
    min_new_unique_for_deep_page: int,
    max_duplicate_ratio_for_deep_page: float,
    time_slice_mode: str,
    enable_query_expansion: bool,
    enable_channel_expansion: bool,
) -> Dict[str, object]:
    time_windows = slice_time_window(published_after, published_before, time_slice_mode)
    initial_branches = build_initial_search_branches(queries, search_orders, time_windows)
    branch_queue: Deque[SearchBranch] = deque(initial_branches)
    visited_branch_keys = {branch.branch_key for branch in initial_branches}
    branch_seen_ids: Dict[Tuple[Optional[str], ...], set[str]] = defaultdict(set)
    query_stats: Dict[str, Dict[str, int]] = {
        query: {
            "search_pages": 0,
            "unique_videos": 0,
            "duplicate_hits": 0,
        }
        for query in queries
    }
    video_query_map: Dict[str, List[str]] = {}
    all_video_ids: List[str] = []
    duplicate_video_hits = 0
    excluded_video_hits = 0
    search_page_count = 0
    search_stop_reason_counts: Dict[str, int] = defaultdict(int)
    search_expansion_counts: Dict[str, int] = defaultdict(int)
    branch_log_rows: List[Dict[str, object]] = []

    max_search_units = search_budget_limit(quota_tracker, search_quota_share, len(queries))
    search_units_started = quota_tracker.units_used
    quota_exceeded = False

    while branch_queue:
        if not quota_tracker.can_afford("search"):
            search_stop_reason_counts["quota_budget_guard"] += 1
            break
        if (quota_tracker.units_used - search_units_started) >= max_search_units:
            search_stop_reason_counts["query_budget_reached"] += 1
            break

        branch = branch_queue.popleft()
        base_query = branch.base_query or branch.query
        if query_stats.get(base_query, {}).get("unique_videos", 0) >= max_videos_per_query:
            search_stop_reason_counts["query_limit_reached"] += 1
            continue

        page_token: Optional[str] = None
        page = 0
        continue_branch = True
        discovered_channel_ids: List[str] = []
        last_stop_reason = "branch_completed"

        while continue_branch and page < max_search_pages_per_query:
            if not quota_tracker.can_afford("search"):
                search_stop_reason_counts["quota_budget_guard"] += 1
                continue_branch = False
                break
            if (quota_tracker.units_used - search_units_started) >= max_search_units:
                search_stop_reason_counts["query_budget_reached"] += 1
                continue_branch = False
                break
            try:
                started = time.perf_counter()
                payload = search_videos_page(
                    session=session,
                    api_key=api_key,
                    branch=branch,
                    page_token=page_token,
                    region_code=region_code,
                    relevance_language=relevance_language,
                    quota_tracker=quota_tracker,
                    sleep_seconds=sleep_seconds,
                )
            except QuotaExceededError:
                quota_exceeded = True
                last_stop_reason = "quota_exceeded"
                continue_branch = False
                break

            page += 1
            search_page_count += 1
            query_stats[base_query]["search_pages"] += 1
            elapsed_time = round(time.perf_counter() - started, 4)
            page_video_ids = payload["video_ids"]
            metrics = compute_page_productivity_stats(
                page_video_ids,
                excluded_video_ids,
                branch_seen_ids[branch.branch_key],
            )

            new_unique_for_query = 0
            page_duplicate_hits = 0
            for video_id in page_video_ids:
                if video_id in excluded_video_ids:
                    excluded_video_hits += 1
                    page_duplicate_hits += 1
                    continue
                if video_id in branch_seen_ids[branch.branch_key]:
                    query_stats[base_query]["duplicate_hits"] += 1
                    duplicate_video_hits += 1
                    page_duplicate_hits += 1
                    continue

                branch_seen_ids[branch.branch_key].add(video_id)
                if video_id not in video_query_map:
                    all_video_ids.append(video_id)
                    video_query_map[video_id] = [base_query]
                    new_unique_for_query += 1
                elif base_query not in video_query_map[video_id]:
                    video_query_map[video_id].append(base_query)

            query_stats[base_query]["unique_videos"] = sum(
                1 for video_id, attached_queries in video_query_map.items() if base_query in attached_queries
            )

            should_continue, decision_reason = should_continue_pagination(
                page=page,
                metrics=metrics,
                min_new_unique_for_deep_page=min_new_unique_for_deep_page,
                max_duplicate_ratio_for_deep_page=max_duplicate_ratio_for_deep_page,
            )
            if page >= max_search_pages_per_query:
                should_continue = False
                decision_reason = "max_pages_reached"
            elif not payload["next_page_token"]:
                should_continue = False
                decision_reason = "no_next_page_token"

            discovered_channel_ids.extend(
                [
                    str(item.get("snippet", {}).get("channelId", "")).strip()
                    for item in payload.get("items", [])
                    if str(item.get("snippet", {}).get("channelId", "")).strip()
                ]
            )

            branch_log_rows.append(
                {
                    "query": branch.query,
                    "normalized_query": branch.normalized_query,
                    "order": branch.order,
                    "published_after": branch.time_window.published_after or "",
                    "published_before": branch.time_window.published_before or "",
                    "page": page,
                    "results_count": metrics.results_count,
                    "new_unique_count": metrics.new_unique_count,
                    "duplicate_count": metrics.duplicate_count,
                    "duplicate_ratio": metrics.duplicate_ratio,
                    "relevant_count_after_filter": metrics.relevant_count_after_filter,
                    "stopped_reason": "" if should_continue else decision_reason,
                    "elapsed_time": elapsed_time,
                    "quota_estimate": quota_tracker.units_used,
                    "branch_source": branch.source,
                    "branch_depth": branch.depth,
                    "channel_id": branch.channel_id or "",
                    "continued_to_next_page": should_continue,
                }
            )

            print_progress(
                "[search] "
                f"{branch.query} | order={branch.order} | window={branch.time_window.label} | "
                f"page={page} | new_unique={new_unique_for_query} | duplicates={page_duplicate_hits}"
            )

            page_token = payload["next_page_token"]
            continue_branch = should_continue
            last_stop_reason = decision_reason

        search_stop_reason_counts[last_stop_reason] += 1
        if quota_exceeded:
            break
        if enable_query_expansion and last_stop_reason in {
            "page1_zero_new_unique",
            "page1_low_new_unique_high_duplicate_ratio",
            "page1_not_productive_enough",
            "pageN_low_productivity",
            "pageN_high_duplicate_ratio",
        }:
            for expansion in build_branch_expansions(
                branch,
                search_orders=search_orders,
                time_slice_mode=time_slice_mode,
                enable_channel_expansion=enable_channel_expansion,
                discovered_channel_ids=discovered_channel_ids,
            ):
                if expansion.branch_key in visited_branch_keys:
                    continue
                visited_branch_keys.add(expansion.branch_key)
                branch_queue.append(expansion)
                search_expansion_counts[expansion.source] += 1

    return {
        "all_video_ids": list(dict.fromkeys(all_video_ids)),
        "video_query_map": video_query_map,
        "query_stats": query_stats,
        "duplicate_video_hits": duplicate_video_hits,
        "excluded_video_hits": excluded_video_hits,
        "search_budget_units": max_search_units,
        "quota_exceeded": quota_exceeded,
        "search_branch_count": len(visited_branch_keys),
        "search_page_count": search_page_count,
        "search_stop_reason_counts": dict(search_stop_reason_counts),
        "search_expansion_counts": dict(search_expansion_counts),
        "search_branch_log_rows": branch_log_rows,
    }


def download_comments_round_robin(
    session: requests.Session,
    api_key: str,
    videos: List[VideoRecord],
    max_comments_per_video: int,
    comment_order: str,
    include_replies: bool,
    quota_tracker: QuotaTracker,
    sleep_seconds: float,
    initial_cursors: Optional[List[CommentCursor]] = None,
    existing_comment_ids: Optional[set[str]] = None,
) -> Dict[str, object]:
    cursor_map: Dict[str, CommentCursor] = {}
    if initial_cursors:
        cursor_map = {cursor.video.video_id: cursor for cursor in initial_cursors}
    cursors = []
    for video in videos:
        cursor = cursor_map.get(video.video_id)
        if cursor is None:
            cursor = CommentCursor(video=video)
        else:
            cursor.video = video
        if (video.comment_count or 0) > 0:
            cursors.append(cursor)

    known_comment_ids = existing_comment_ids or set()
    new_comments: List[Dict[str, object]] = []
    stats_rows: List[Dict[str, object]] = []
    processed_ids: set[str] = set()
    round_number = 0
    quota_exceeded = False

    while True:
        active_cursors = [
            cursor
            for cursor in cursors
            if not cursor.exhausted and cursor.downloaded_count < max_comments_per_video
        ]
        if not active_cursors or not quota_tracker.can_afford("commentThreads"):
            break

        round_number += 1
        round_downloaded = 0
        print_progress(
            f"[comments] round={round_number} active_videos={len(active_cursors)} "
            f"quota_left_before_reserve={quota_tracker.remaining_usable()}"
        )

        for cursor in active_cursors:
            if not quota_tracker.can_afford("commentThreads"):
                break
            try:
                payload = fetch_comment_threads_page(
                    session=session,
                    api_key=api_key,
                    cursor=cursor,
                    comment_order=comment_order,
                    include_replies=include_replies,
                    per_video_limit=max_comments_per_video,
                    quota_tracker=quota_tracker,
                    sleep_seconds=sleep_seconds,
                )
            except QuotaExceededError:
                quota_exceeded = True
                break
            cursor.page_requests += 1
            rows = payload["rows"]
            if cursor.replay_pages_remaining > 0:
                cursor.replay_pages_remaining -= 1
                cursor.page_token = payload["next_page_token"]
                cursor.exhausted = payload["exhausted"] and cursor.replay_pages_remaining == 0
                if cursor.exhausted and payload.get("terminal_reason"):
                    cursor.terminal_reason = str(payload["terminal_reason"])
                continue

            unique_rows = []
            for row in rows:
                comment_id = str(row.get("comment_id", ""))
                if comment_id and comment_id in known_comment_ids:
                    continue
                if comment_id:
                    known_comment_ids.add(comment_id)
                unique_rows.append(row)

            cursor.downloaded_count += len(unique_rows)
            cursor.page_token = payload["next_page_token"]
            cursor.exhausted = (
                (payload["exhausted"] and cursor.replay_pages_remaining == 0)
                or cursor.downloaded_count >= max_comments_per_video
            )
            if cursor.downloaded_count >= max_comments_per_video:
                cursor.terminal_reason = "hit_run_limit"
            elif payload.get("terminal_reason"):
                cursor.terminal_reason = str(payload["terminal_reason"])
            new_comments.extend(unique_rows)
            round_downloaded += len(unique_rows)

        if round_downloaded == 0:
            if not any(cursor.replay_pages_remaining > 0 for cursor in active_cursors):
                break
        if quota_exceeded:
            break

    for cursor in cursors:
        stats_rows.append(
            build_video_comment_stats(
                video=cursor.video,
                downloaded_count=cursor.downloaded_count,
                page_requests=cursor.page_requests,
                max_comments=max_comments_per_video,
                terminal_reason=cursor.terminal_reason,
            )
        )
        processed_ids.add(cursor.video.video_id)

    for video in videos:
        if video.video_id not in processed_ids:
            stats_rows.append(
                build_video_comment_stats(
                    video=video,
                    downloaded_count=0,
                    page_requests=0,
                    max_comments=max_comments_per_video,
                    terminal_reason="",
                )
            )

    return {
        "comments": new_comments,
        "video_comment_stats": stats_rows,
        "rounds": round_number,
        "cursors": cursors,
        "quota_exceeded": quota_exceeded,
    }


def main() -> int:
    args = parse_args()
    if not args.api_key:
        print(
            "Не найден API-ключ. Укажите --api-key или задайте переменную окружения "
            "YOUTUBE_API_KEY.",
            file=sys.stderr,
        )
        return 1

    if args.resume_from_dir and args.output_dir == "output":
        output_dir = ensure_output_dir(args.resume_from_dir)
    else:
        output_dir = ensure_output_dir(args.output_dir)
    session = make_session()
    quota_tracker = QuotaTracker(
        daily_limit=args.daily_quota_limit,
        reserve=args.quota_reserve,
    )

    try:
        excluded_video_ids = load_excluded_video_ids(args)
        if args.resume_from_dir:
            resume_dir = Path(args.resume_from_dir)
            resume_inputs = load_resume_inputs(
                resume_dir=resume_dir,
                max_comments_per_video=args.max_comments_per_video,
                excluded_video_ids=excluded_video_ids,
            )
            videos = list(resume_inputs["videos"])
            existing_comments = filter_comment_rows(
                load_existing_comments(resume_dir / "youtube_comments.csv"),
                excluded_video_ids,
            )
            initial_comment_count = len(existing_comments)
            replaying = sum(
                1 for cursor in resume_inputs["cursors"] if cursor.replay_pages_remaining > 0
            )
            print_progress(
                f"[resume] dir={resume_dir} | videos={len(videos)} | "
                f"existing_comments={initial_comment_count} | replay_needed={replaying}"
            )

            if args.skip_comments:
                comments_result = build_empty_comment_result(videos, args.max_comments_per_video)
            else:
                comments_result = download_comments_round_robin(
                    session=session,
                    api_key=args.api_key,
                    videos=videos,
                    max_comments_per_video=args.max_comments_per_video,
                    comment_order=args.comment_order,
                    include_replies=args.include_replies,
                    quota_tracker=quota_tracker,
                    sleep_seconds=args.sleep,
                    initial_cursors=resume_inputs["cursors"],
                    existing_comment_ids=resume_inputs["existing_comment_ids"],
                )
            merged_comments = existing_comments + comments_result["comments"]
            query_stats = {}
            duplicate_video_hits = 0
            excluded_video_hits = len(excluded_video_ids)
            search_strategy = {
                "mode": "resume",
                "resume_from_dir": str(resume_dir),
                "comment_order": args.comment_order,
                "max_comments_per_video": args.max_comments_per_video,
                "comment_rounds_completed": comments_result["rounds"],
                "resume_state_available": resume_inputs["has_resume_state"],
                "fallback_replay_videos": replaying,
                "excluded_video_ids_count": len(excluded_video_ids),
                "skip_comments": args.skip_comments,
            }
        else:
            try:
                queries = load_queries(args)
            except FileNotFoundError as exc:
                print(str(exc), file=sys.stderr)
                return 1

            search_orders = args.search_orders or list(DEFAULT_SEARCH_ORDERS)
            print_progress(
                f"[start] queries={len(queries)} | search_orders={','.join(search_orders)} | "
                f"usable_quota={quota_tracker.usable_limit}"
            )

            if args.dry_run_search_plan:
                plan = build_search_plan(
                    queries=queries,
                    search_orders=search_orders,
                    published_after=args.published_after,
                    published_before=args.published_before,
                    time_slice_mode=args.time_slice_mode,
                )
                dry_run_rows = [
                    {
                        "query": branch.query,
                        "normalized_query": branch.normalized_query,
                        "order": branch.order,
                        "published_after": branch.time_window.published_after or "",
                        "published_before": branch.time_window.published_before or "",
                        "page": 0,
                        "results_count": 0,
                        "new_unique_count": 0,
                        "duplicate_count": 0,
                        "duplicate_ratio": 0.0,
                        "relevant_count_after_filter": 0,
                        "stopped_reason": "dry_run_plan",
                        "elapsed_time": 0.0,
                        "quota_estimate": 0,
                        "branch_source": branch.source,
                        "branch_depth": branch.depth,
                        "channel_id": branch.channel_id or "",
                        "continued_to_next_page": False,
                    }
                    for branch in plan
                ]
                append_search_branch_logs(output_dir, dry_run_rows)
                summary = {
                    "mode": "dry_run_search_plan",
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "query_count": len(queries),
                    "search_orders": search_orders,
                    "time_slice_mode": args.time_slice_mode,
                    "branch_count": len(plan),
                    "branches": [
                        {
                            "query": branch.query,
                            "order": branch.order,
                            "published_after": branch.time_window.published_after,
                            "published_before": branch.time_window.published_before,
                            "time_window_label": branch.time_window.label,
                            "branch_source": branch.source,
                            "branch_depth": branch.depth,
                            "channel_id": branch.channel_id,
                        }
                        for branch in plan
                    ],
                }
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                print_progress(f"[saved] {output_dir / SEARCH_BRANCH_LOG_JSONL}")
                print_progress(f"[saved] {output_dir / SEARCH_BRANCH_LOG_CSV}")
                return 0

            search_result = collect_video_ids(
                session=session,
                api_key=args.api_key,
                queries=queries,
                search_orders=search_orders,
                max_videos_per_query=args.max_videos_per_query,
                max_search_pages_per_query=args.max_search_pages_per_query,
                region_code=args.region_code,
                relevance_language=args.relevance_language,
                published_after=args.published_after,
                published_before=args.published_before,
                quota_tracker=quota_tracker,
                search_quota_share=args.search_quota_share,
                sleep_seconds=args.sleep,
                excluded_video_ids=excluded_video_ids,
                min_new_unique_for_deep_page=args.min_new_unique_for_deep_page,
                max_duplicate_ratio_for_deep_page=args.max_duplicate_ratio_for_deep_page,
                time_slice_mode=args.time_slice_mode,
                enable_query_expansion=args.enable_query_expansion,
                enable_channel_expansion=args.enable_channel_expansion,
            )
            append_search_branch_logs(output_dir, search_result["search_branch_log_rows"])

            unique_video_ids = search_result["all_video_ids"]
            if not unique_video_ids:
                summary = {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "video_count": 0,
                    "comment_count": 0,
                    "query_stats": search_result["query_stats"],
                    "video_terminal_reason_counts": {},
                    "top_videos": [],
                    "search_strategy": {
                        "mode": "fresh",
                        "search_orders": search_orders,
                        "max_videos_per_query": args.max_videos_per_query,
                        "max_search_pages_per_query": args.max_search_pages_per_query,
                        "search_quota_share": args.search_quota_share,
                        "min_new_unique_for_deep_page": args.min_new_unique_for_deep_page,
                        "max_duplicate_ratio_for_deep_page": args.max_duplicate_ratio_for_deep_page,
                        "time_slice_mode": args.time_slice_mode,
                        "enable_query_expansion": args.enable_query_expansion,
                        "enable_channel_expansion": args.enable_channel_expansion,
                        "comment_order": args.comment_order,
                        "max_comments_per_video": args.max_comments_per_video,
                        "comment_rounds_completed": 0,
                        "search_budget_units": search_result["search_budget_units"],
                        "excluded_video_ids_count": len(excluded_video_ids),
                        "skip_comments": args.skip_comments,
                        "stopped_due_to_quota": search_result["quota_exceeded"],
                    },
                    "duplicate_video_hits_skipped": search_result["duplicate_video_hits"],
                    "excluded_video_ids_count": len(excluded_video_ids),
                    "excluded_video_hits_skipped": search_result["excluded_video_hits"],
                    "quota_estimate": quota_tracker.as_dict(),
                    "new_comments_downloaded_this_run": 0,
                    "stopped_due_to_quota": search_result["quota_exceeded"],
                    "search_branch_count": search_result["search_branch_count"],
                    "search_page_count": search_result["search_page_count"],
                    "search_stop_reason_counts": search_result["search_stop_reason_counts"],
                    "search_expansion_counts": search_result["search_expansion_counts"],
                }
                write_summary_json(output_dir, summary)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                print_progress("По заданным запросам не найдено видео.")
                return 0

            videos, videos_quota_exceeded = fetch_video_details(
                session=session,
                api_key=args.api_key,
                video_ids=unique_video_ids,
                query_map=search_result["video_query_map"],
                quota_tracker=quota_tracker,
                sleep_seconds=args.sleep,
            )
            videos.sort(
                key=lambda video: (video.comment_count or 0, video.view_count or 0),
                reverse=True,
            )
            print_progress(
                f"[videos] уникальных видео={len(videos)} | "
                f"повторов пропущено={search_result['duplicate_video_hits']}"
            )

            if args.skip_comments:
                comments_result = build_empty_comment_result(videos, args.max_comments_per_video)
            else:
                comments_result = download_comments_round_robin(
                    session=session,
                    api_key=args.api_key,
                    videos=videos,
                    max_comments_per_video=args.max_comments_per_video,
                    comment_order=args.comment_order,
                    include_replies=args.include_replies,
                    quota_tracker=quota_tracker,
                    sleep_seconds=args.sleep,
                )
            merged_comments = comments_result["comments"]
            query_stats = search_result["query_stats"]
            duplicate_video_hits = search_result["duplicate_video_hits"]
            excluded_video_hits = search_result["excluded_video_hits"]
            search_strategy = {
                "mode": "fresh",
                "search_orders": search_orders,
                "max_videos_per_query": args.max_videos_per_query,
                "max_search_pages_per_query": args.max_search_pages_per_query,
                "search_quota_share": args.search_quota_share,
                "min_new_unique_for_deep_page": args.min_new_unique_for_deep_page,
                "max_duplicate_ratio_for_deep_page": args.max_duplicate_ratio_for_deep_page,
                "time_slice_mode": args.time_slice_mode,
                "enable_query_expansion": args.enable_query_expansion,
                "enable_channel_expansion": args.enable_channel_expansion,
                "comment_order": args.comment_order,
                "max_comments_per_video": args.max_comments_per_video,
                "comment_rounds_completed": comments_result["rounds"],
                "search_budget_units": search_result["search_budget_units"],
                "excluded_video_ids_count": len(excluded_video_ids),
                "skip_comments": args.skip_comments,
            }
            search_strategy["stopped_due_to_quota"] = (
                search_result["quota_exceeded"] or videos_quota_exceeded
            )

        summary = summarise(
            comments=merged_comments,
            videos=videos,
            query_stats=query_stats,
            video_comment_stats=comments_result["video_comment_stats"],
        )
        summary["search_strategy"] = search_strategy
        summary["duplicate_video_hits_skipped"] = duplicate_video_hits
        summary["excluded_video_ids_count"] = len(excluded_video_ids)
        summary["excluded_video_hits_skipped"] = excluded_video_hits
        summary["quota_estimate"] = quota_tracker.as_dict()
        summary["new_comments_downloaded_this_run"] = len(comments_result["comments"])
        summary["stopped_due_to_quota"] = (
            comments_result.get("quota_exceeded", False)
            or search_strategy.get("stopped_due_to_quota", False)
        )
        if not args.resume_from_dir:
            summary["search_branch_count"] = search_result["search_branch_count"]
            summary["search_page_count"] = search_result["search_page_count"]
            summary["search_stop_reason_counts"] = search_result["search_stop_reason_counts"]
            summary["search_expansion_counts"] = search_result["search_expansion_counts"]
        if args.resume_from_dir:
            summary["existing_comments_before_resume"] = initial_comment_count

        saved_paths = save_full_state(
            output_dir=output_dir,
            summary=summary,
            videos=videos,
            comments=merged_comments,
            video_comment_stats=comments_result["video_comment_stats"],
            cursors=comments_result["cursors"],
        )

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print_progress(f"[saved] {saved_paths['videos_path']}")
        print_progress(f"[saved] {saved_paths['comments_path']}")
        print_progress(f"[saved] {saved_paths['stats_path']}")
        print_progress(f"[saved] {saved_paths['summary_path']}")
        print_progress(f"[saved] {saved_paths['resume_state_path']}")
        if summary["stopped_due_to_quota"]:
            print_progress("[stop] остановка по quotaExceeded, частичные результаты сохранены")
        return 0
    except KeyboardInterrupt:
        print("Остановлено пользователем.", file=sys.stderr)
        return 130
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (requests.RequestException, YouTubeApiError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
