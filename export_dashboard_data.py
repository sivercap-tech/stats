#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспортирует статические данные dashboard в docs/dashboard_data.json."
    )
    parser.add_argument("--base-dir", default=".", help="Корень проекта с output_* папками.")
    parser.add_argument("--output", default="docs/dashboard_data.json", help="Куда сохранить JSON.")
    return parser.parse_args()


def find_output_directories(base_dir: Path) -> List[str]:
    return [
        path.name
        for path in sorted(base_dir.iterdir())
        if path.is_dir() and path.name.startswith("output_")
    ]


def read_json(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def parse_int(value: object) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(str(value)))
    except ValueError:
        return 0


def build_stats(base_dir: Path, directory_name: str) -> Dict[str, object]:
    directory = base_dir / directory_name
    summary = read_json(directory / "summary.json")
    video_rows = read_csv_rows(directory / "video_comment_stats.csv")
    top_videos = sorted(
        video_rows,
        key=lambda row: parse_int(row.get("api_reported_comment_count")),
        reverse=True,
    )[:12]
    api_total = sum(parse_int(row.get("api_reported_comment_count")) for row in video_rows)
    downloaded_total = sum(parse_int(row.get("downloaded_comment_count")) for row in video_rows)
    query_rows = [
        {
            "query": query,
            "search_pages": data.get("search_pages", 0),
            "unique_videos": data.get("unique_videos", 0),
            "duplicate_hits": data.get("duplicate_hits", 0),
        }
        for query, data in (summary.get("query_stats", {}) or {}).items()
    ]

    mtimes = []
    for file_name in ["summary.json", "video_comment_stats.csv", "youtube_comments.csv", "youtube_videos.csv"]:
        path = directory / file_name
        if path.exists():
            mtimes.append(path.stat().st_mtime_ns)

    return {
        "directory": directory_name,
        "summary": summary,
        "video_count": len(read_csv_rows(directory / "youtube_videos.csv")),
        "comment_count": parse_int(summary.get("comment_count")),
        "coverage": {
            "api_reported_comment_count_total": api_total,
            "downloaded_comment_count_total": downloaded_total,
        },
        "top_videos": top_videos,
        "query_rows": query_rows,
        "update_token": str(max(mtimes) if mtimes else 0),
    }


def main() -> int:
    args = parse_args()
    base_dir = Path(args.base_dir).resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (base_dir / output_path).resolve()

    directories = find_output_directories(base_dir)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_dir": str(base_dir),
        "directories": directories,
        "datasets": [build_stats(base_dir, directory) for directory in directories],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
