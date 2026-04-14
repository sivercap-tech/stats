#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Экспортирует статические данные dashboard в docs/dashboard_data.json."
    )
    parser.add_argument("--base-dir", default=".", help="Корень проекта с output_* папками.")
    parser.add_argument("--output", default="docs/dashboard_data.json", help="Куда сохранить JSON.")
    parser.add_argument(
        "--benchmark-dir",
        default="",
        help="Опциональная папка с benchmark CSV. Если указана, benchmarks берутся только из нее.",
    )
    parser.add_argument(
        "--benchmark-include",
        action="append",
        default=[],
        help="Взять только benchmark CSV, чьи пути содержат эту строку. Можно указать несколько раз.",
    )
    parser.add_argument(
        "--benchmark-exclude",
        action="append",
        default=[],
        help="Исключить benchmark CSV, чьи пути содержат эту строку. Можно указать несколько раз.",
    )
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
        sample = file.read(4096)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except csv.Error:
            dialect = csv.excel
        return list(csv.DictReader(file, dialect=dialect))


def parse_int(value: object) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(str(value)))
    except ValueError:
        return 0


def parse_float(value: object) -> float:
    if value in (None, ""):
        return 0.0
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return 0.0


def slugify(value: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in value.strip())
    return "-".join(part for part in cleaned.split("-") if part)


def summarize_counts(rows: List[Dict[str, str]], key: str, limit: int = 6) -> List[Dict[str, object]]:
    counts: Dict[str, int] = {}
    for row in rows:
        label = str(row.get(key) or "unknown").strip() or "unknown"
        counts[label] = counts.get(label, 0) + 1
    total = sum(counts.values()) or 1
    return [
        {
            "label": label,
            "count": count,
            "share": count / total,
        }
        for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def path_matches_filters(path: Path, include_filters: List[str], exclude_filters: List[str], base_dir: Path) -> bool:
    relative = str(path.relative_to(base_dir))
    include_ok = not include_filters or any(token in relative for token in include_filters)
    exclude_hit = any(token in relative for token in exclude_filters)
    return include_ok and not exclude_hit


def find_benchmark_files(
    search_root: Path,
    base_dir: Path,
    include_filters: List[str],
    exclude_filters: List[str],
) -> Tuple[List[Path], List[Path]]:
    result_files: List[Path] = []
    failed_files: List[Path] = []
    for path in sorted(search_root.rglob("*benchmark*.csv")):
        if not path.is_file():
            continue
        if not path_matches_filters(path, include_filters, exclude_filters, base_dir):
            continue
        rows = read_csv_rows(path)
        if not rows:
            continue
        headers = set(rows[0].keys())
        if {"provider", "model", "decision"}.issubset(headers):
            result_files.append(path)
        elif {"provider", "model", "error"}.issubset(headers):
            failed_files.append(path)
    return result_files, failed_files


def build_benchmark_run(path: Path, base_dir: Path) -> Dict[str, object]:
    rows = read_csv_rows(path)
    if not rows:
        return {}

    allowed_decisions = {"include", "exclude", "borderline"}
    valid_rows = [row for row in rows if str(row.get("decision") or "").strip() in allowed_decisions]
    if not valid_rows:
        return {}

    provider = str(rows[0].get("provider") or "unknown")
    model = str(rows[0].get("model") or "unknown")
    sample_count = len(rows)
    classified_count = len(valid_rows)
    pass_count = sum(1 for row in valid_rows if str(row.get("passes_filter")).lower() == "true")
    confidence_values = [parse_float(row.get("confidence")) for row in valid_rows if row.get("confidence") not in (None, "")]
    topic_values = [parse_float(row.get("topic_centrality")) for row in valid_rows if row.get("topic_centrality") not in (None, "")]
    relative_path = path.relative_to(base_dir)
    title = f"{provider.title()} / {model}"

    examples = sorted(
        valid_rows,
        key=lambda row: parse_float(row.get("confidence")),
        reverse=True,
    )[:3]

    return {
        "id": slugify(str(relative_path.with_suffix(""))),
        "title": title,
        "provider": provider,
        "model": model,
        "path": str(relative_path),
        "sample_count": sample_count,
        "classified_count": classified_count,
        "pass_count": pass_count,
        "pass_rate": pass_count / classified_count if classified_count else 0,
        "avg_confidence": sum(confidence_values) / len(confidence_values) if confidence_values else 0,
        "avg_topic_centrality": sum(topic_values) / len(topic_values) if topic_values else 0,
        "decision_mix": summarize_counts(valid_rows, "decision"),
        "geography_mix": summarize_counts(
            [row for row in valid_rows if row.get("geographic_context") not in (None, "")],
            "geographic_context",
        ),
        "object_mix": summarize_counts(
            [row for row in valid_rows if row.get("object_type") not in (None, "")],
            "object_type",
        ),
        "anchor_mix": summarize_counts(
            [row for row in valid_rows if row.get("migration_anchor") not in (None, "")],
            "migration_anchor",
        ),
        "examples": [
            {
                "video_id": row.get("video_id", ""),
                "title": row.get("title", ""),
                "decision": row.get("decision", ""),
                "confidence": parse_float(row.get("confidence")),
                "reason": row.get("reason", ""),
            }
            for row in examples
        ],
    }


def build_failed_benchmark_runs(paths: List[Path], base_dir: Path) -> List[Dict[str, object]]:
    failed_runs: List[Dict[str, object]] = []
    for path in paths:
        rows = read_csv_rows(path)
        if not rows:
            continue
        provider = str(rows[0].get("provider") or "unknown")
        model = str(rows[0].get("model") or "unknown")
        failed_runs.append(
            {
                "id": slugify(str(path.relative_to(base_dir).with_suffix(""))),
                "title": f"{provider.title()} / {model}",
                "provider": provider,
                "model": model,
                "path": str(path.relative_to(base_dir)),
                "error_count": len(rows),
                "examples": [
                    {
                        "video_id": row.get("video_id", ""),
                        "title": row.get("title", ""),
                        "error": row.get("error", ""),
                    }
                    for row in rows[:3]
                ],
            }
        )
    return failed_runs


def build_benchmarks(
    base_dir: Path,
    benchmark_dir: str,
    include_filters: List[str],
    exclude_filters: List[str],
) -> Dict[str, object]:
    search_root = base_dir
    if benchmark_dir:
        requested_dir = Path(benchmark_dir)
        search_root = requested_dir if requested_dir.is_absolute() else (base_dir / requested_dir)
        search_root = search_root.resolve()

    result_files, failed_files = find_benchmark_files(search_root, base_dir, include_filters, exclude_filters)
    runs = [run for run in (build_benchmark_run(path, base_dir) for path in result_files) if run]
    failed_runs = build_failed_benchmark_runs(failed_files, base_dir)
    total_samples = sum(int(run["sample_count"]) for run in runs)
    total_errors = sum(int(run["error_count"]) for run in failed_runs)
    best_run = max(runs, key=lambda run: (run["pass_rate"], run["avg_confidence"]), default=None)

    provider_counts: Dict[str, int] = {}
    for run in runs:
        provider = str(run["provider"])
        provider_counts[provider] = provider_counts.get(provider, 0) + 1

    providers = [
        {"provider": provider, "run_count": count}
        for provider, count in sorted(provider_counts.items(), key=lambda item: (-item[1], item[0]))
    ]

    return {
        "summary": {
            "run_count": len(runs),
            "failed_run_count": len(failed_runs),
            "sample_count": total_samples,
            "error_count": total_errors,
            "search_root": str(search_root),
            "include_filters": include_filters,
            "exclude_filters": exclude_filters,
            "best_run_id": best_run["id"] if best_run else "",
            "best_run_title": best_run["title"] if best_run else "",
            "best_run_pass_rate": best_run["pass_rate"] if best_run else 0,
        },
        "providers": providers,
        "runs": sorted(runs, key=lambda run: (-run["sample_count"], run["title"])),
        "failed_runs": sorted(failed_runs, key=lambda run: (-run["error_count"], run["title"])),
    }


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
        "benchmarks": build_benchmarks(
            base_dir,
            args.benchmark_dir,
            args.benchmark_include,
            args.benchmark_exclude,
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
