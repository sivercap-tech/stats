#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse


HTML_PAGE = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>YouTube Parser Dashboard</title>
  <style>
    :root {
      --bg: #f3efe6;
      --panel: rgba(255,255,255,0.75);
      --line: rgba(54, 49, 38, 0.12);
      --text: #2f2b24;
      --muted: #72695b;
      --accent: #af3b2d;
      --accent-soft: #f4d7ce;
      --ok: #2f7d4d;
      --warn: #bf7b22;
      --shadow: 0 18px 50px rgba(69, 54, 31, 0.12);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Avenir Next", "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(175,59,45,0.12), transparent 28%),
        radial-gradient(circle at top right, rgba(47,125,77,0.1), transparent 24%),
        linear-gradient(180deg, #fbf8f2 0%, var(--bg) 100%);
    }
    .wrap {
      max-width: 1280px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }
    .hero {
      display: grid;
      gap: 14px;
      margin-bottom: 28px;
    }
    h1 {
      margin: 0;
      font-size: clamp(28px, 5vw, 52px);
      line-height: 0.95;
      letter-spacing: -0.03em;
    }
    .sub {
      color: var(--muted);
      max-width: 820px;
      font-size: 15px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--panel);
      backdrop-filter: blur(12px);
      box-shadow: var(--shadow);
      margin-bottom: 20px;
    }
    select, button {
      border-radius: 12px;
      border: 1px solid var(--line);
      background: white;
      color: var(--text);
      padding: 10px 12px;
      font: inherit;
    }
    button {
      cursor: pointer;
      background: var(--text);
      color: white;
    }
    .status {
      margin-left: auto;
      color: var(--muted);
      font-size: 14px;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 16px;
    }
    .card {
      grid-column: span 3;
      border: 1px solid var(--line);
      border-radius: 22px;
      background: var(--panel);
      backdrop-filter: blur(12px);
      box-shadow: var(--shadow);
      padding: 18px;
      min-height: 132px;
    }
    .card.wide { grid-column: span 6; }
    .card.full { grid-column: 1 / -1; }
    .eyebrow {
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 11px;
      margin-bottom: 8px;
    }
    .metric {
      font-size: clamp(24px, 3vw, 40px);
      line-height: 1;
      font-weight: 700;
      letter-spacing: -0.04em;
      margin: 0 0 6px;
    }
    .small {
      color: var(--muted);
      font-size: 14px;
    }
    .list, .table {
      display: grid;
      gap: 10px;
    }
    .row {
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      font-size: 14px;
    }
    .bar {
      position: relative;
      height: 12px;
      border-radius: 999px;
      background: rgba(54,49,38,0.08);
      overflow: hidden;
      margin-top: 8px;
    }
    .bar > span {
      position: absolute;
      inset: 0 auto 0 0;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), #d06a50);
      border-radius: inherit;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 10px;
      border-radius: 999px;
      background: rgba(255,255,255,0.8);
      border: 1px solid var(--line);
      font-size: 13px;
    }
    .ok { color: var(--ok); }
    .warn { color: var(--warn); }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    @media (max-width: 1100px) {
      .card, .card.wide { grid-column: span 6; }
    }
    @media (max-width: 720px) {
      .card, .card.wide, .card.full { grid-column: 1 / -1; }
      .status { margin-left: 0; width: 100%; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Parser Live Dashboard</h1>
      <div class="sub">Локальная панель по выгруженным видео и комментариям. Обновляется автоматически по мере изменения файлов в папках <span class="mono">output_*</span>.</div>
    </section>
    <div class="toolbar">
      <label>
        <span class="small">Папка данных</span><br />
        <select id="dataset"></select>
      </label>
      <button id="refresh">Обновить</button>
      <div class="status" id="status">Загрузка...</div>
    </div>
    <div class="grid" id="dashboard"></div>
  </div>
  <script>
    const datasetSelect = document.getElementById("dataset");
    const refreshButton = document.getElementById("refresh");
    const statusNode = document.getElementById("status");
    const dashboard = document.getElementById("dashboard");
    let lastUpdateToken = "";

    function formatInt(value) {
      return new Intl.NumberFormat("ru-RU").format(Number(value || 0));
    }

    function formatPct(value) {
      return `${(Number(value || 0) * 100).toFixed(1)}%`;
    }

    function escapeHtml(text) {
      return String(text ?? "").replace(/[&<>"]/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;"
      }[char]));
    }

    async function loadDirectories(selected) {
      const response = await fetch("/api/directories");
      const payload = await response.json();
      datasetSelect.innerHTML = "";
      for (const name of payload.directories) {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name;
        if (name === selected) option.selected = true;
        datasetSelect.appendChild(option);
      }
      if (!datasetSelect.value && payload.directories.length) {
        datasetSelect.value = payload.directories[0];
      }
      return datasetSelect.value;
    }

    function metricCard(title, value, note) {
      return `
        <article class="card">
          <div class="eyebrow">${escapeHtml(title)}</div>
          <div class="metric">${escapeHtml(value)}</div>
          <div class="small">${escapeHtml(note)}</div>
        </article>
      `;
    }

    function render(payload) {
      const summary = payload.summary || {};
      const coverage = payload.coverage || {};
      const quota = summary.quota_estimate || {};
      const terminal = summary.video_terminal_reason_counts || {};
      const topVideos = payload.top_videos || [];
      const queries = payload.query_rows || [];

      const quotaShare = quota.daily_limit ? quota.units_used_estimate / quota.daily_limit : 0;
      const reportedCoverage = coverage.api_reported_comment_count_total
        ? coverage.downloaded_comment_count_total / coverage.api_reported_comment_count_total
        : 0;

      dashboard.innerHTML = `
        ${metricCard("Видео", formatInt(summary.video_count || payload.video_count || 0), "Число видео в выбранной папке")}
        ${metricCard("Комментарии", formatInt(summary.comment_count || payload.comment_count || 0), "Сейчас лежат в youtube_comments.csv")}
        ${metricCard("API Reported", formatInt(coverage.api_reported_comment_count_total || 0), "Сколько комментариев суммарно сообщает YouTube API")}
        ${metricCard("Покрытие", formatPct(reportedCoverage), "Скачано от API-reported commentCount")}

        <article class="card wide">
          <div class="eyebrow">Квота</div>
          <div class="metric">${formatInt(quota.units_used_estimate || 0)} / ${formatInt(quota.daily_limit || 0)}</div>
          <div class="small">Осталось до лимита: ${formatInt(quota.units_remaining_estimate || 0)}. До резервного порога: ${formatInt(quota.units_remaining_before_reserve_estimate || 0)}.</div>
          <div class="bar"><span style="width:${Math.min(quotaShare * 100, 100)}%"></span></div>
          <div class="list" style="margin-top:14px;">
            ${Object.entries(quota.endpoint_units_estimate || {}).map(([name, value]) => `
              <div class="row"><span class="mono">${escapeHtml(name)}</span><strong>${formatInt(value)}</strong></div>
            `).join("") || '<div class="small">Нет данных по квоте.</div>'}
          </div>
        </article>

        <article class="card wide">
          <div class="eyebrow">Состояния Видео</div>
          <div class="list">
            ${Object.entries(terminal).map(([name, value]) => `
              <div class="row"><span class="mono">${escapeHtml(name)}</span><strong>${formatInt(value)}</strong></div>
            `).join("") || '<div class="small">Сводка еще не сформирована.</div>'}
          </div>
          <div style="margin-top:14px;" class="small">
            excluded_video_ids_count: ${formatInt(summary.excluded_video_ids_count || 0)}<br />
            excluded_video_hits_skipped: ${formatInt(summary.excluded_video_hits_skipped || 0)}<br />
            stopped_due_to_quota: ${summary.stopped_due_to_quota ? 'yes' : 'no'}
          </div>
        </article>

        <article class="card full">
          <div class="eyebrow">Top Videos By Reported Comments</div>
          <table>
            <thead>
              <tr>
                <th>Видео</th>
                <th>API Reported</th>
                <th>Скачано</th>
                <th>Причина</th>
                <th>Канал</th>
              </tr>
            </thead>
            <tbody>
              ${topVideos.map(row => `
                <tr>
                  <td><a href="${escapeHtml(row.video_url || '#')}" target="_blank" rel="noreferrer">${escapeHtml(row.video_title || row.title || row.video_id)}</a></td>
                  <td>${formatInt(row.api_reported_comment_count || row.comment_count || 0)}</td>
                  <td>${formatInt(row.downloaded_comment_count || 0)}</td>
                  <td class="mono">${escapeHtml(row.terminal_reason || "")}</td>
                  <td>${escapeHtml(row.video_channel || row.channel_title || "")}</td>
                </tr>
              `).join("") || '<tr><td colspan="5">Нет данных.</td></tr>'}
            </tbody>
          </table>
        </article>

        <article class="card full">
          <div class="eyebrow">Запросы</div>
          <table>
            <thead>
              <tr>
                <th>Запрос</th>
                <th>Страниц</th>
                <th>Уникальных видео</th>
                <th>Дубли</th>
              </tr>
            </thead>
            <tbody>
              ${queries.map(row => `
                <tr>
                  <td>${escapeHtml(row.query)}</td>
                  <td>${formatInt(row.search_pages)}</td>
                  <td>${formatInt(row.unique_videos)}</td>
                  <td>${formatInt(row.duplicate_hits)}</td>
                </tr>
              `).join("") || '<tr><td colspan="4">По выбранной папке нет query_stats.</td></tr>'}
            </tbody>
          </table>
        </article>
      `;

      statusNode.innerHTML = `
        <span class="pill">Папка: <strong>${escapeHtml(payload.directory)}</strong></span>
        <span class="pill">Обновлено: <strong>${escapeHtml(payload.refreshed_at || "-")}</strong></span>
        <span class="pill ${summary.stopped_due_to_quota ? 'warn' : 'ok'}">quota stop: <strong>${summary.stopped_due_to_quota ? 'yes' : 'no'}</strong></span>
      `;
    }

    async function loadDashboard(force = false) {
      const directory = datasetSelect.value || await loadDirectories();
      const response = await fetch(`/api/stats?dir=${encodeURIComponent(directory)}`);
      const payload = await response.json();
      if (!force && payload.update_token === lastUpdateToken) {
        statusNode.innerHTML = `
          <span class="pill">Папка: <strong>${escapeHtml(payload.directory)}</strong></span>
          <span class="pill">Без изменений</span>
          <span class="pill">Проверено: <strong>${escapeHtml(payload.refreshed_at || "-")}</strong></span>
        `;
        return;
      }
      lastUpdateToken = payload.update_token || "";
      render(payload);
    }

    datasetSelect.addEventListener("change", () => {
      lastUpdateToken = "";
      loadDashboard(true);
    });
    refreshButton.addEventListener("click", () => loadDashboard(true));

    (async () => {
      await loadDirectories();
      await loadDashboard(true);
      setInterval(() => loadDashboard(false), 5000);
    })();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Локальный dashboard по output_* папкам.")
    parser.add_argument("--host", default="127.0.0.1", help="Host для web-сервера.")
    parser.add_argument("--port", type=int, default=8008, help="Port для web-сервера.")
    parser.add_argument(
        "--base-dir",
        default=".",
        help="Корневая папка проекта, где лежат output_* директории.",
    )
    return parser.parse_args()


def find_output_directories(base_dir: Path) -> List[str]:
    directories = [
        path.name
        for path in sorted(base_dir.iterdir())
        if path.is_dir() and path.name.startswith("output_")
    ]
    return directories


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

    refreshed_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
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
        "refreshed_at": refreshed_at,
        "update_token": str(max(mtimes) if mtimes else 0),
    }


class DashboardHandler(BaseHTTPRequestHandler):
    base_dir: Path = Path(".")

    def _json(self, payload: Dict[str, object], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, content: str) -> None:
        body = content.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._html(HTML_PAGE)
            return
        if parsed.path == "/api/directories":
            directories = find_output_directories(self.base_dir)
            self._json({"directories": directories})
            return
        if parsed.path == "/api/stats":
            directories = find_output_directories(self.base_dir)
            if not directories:
                self._json({"error": "Не найдено output_* папок."}, status=HTTPStatus.NOT_FOUND)
                return
            query = parse_qs(parsed.query)
            directory_name = query.get("dir", [directories[0]])[0]
            if directory_name not in directories:
                self._json({"error": f"Неизвестная папка: {directory_name}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                self._json(build_stats(self.base_dir, directory_name))
            except Exception as exc:  # noqa: BLE001
                self._json({"error": html.escape(str(exc))}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def main() -> int:
    args = parse_args()
    base_dir = Path(args.base_dir).resolve()
    DashboardHandler.base_dir = base_dir
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard: http://{args.host}:{args.port}", flush=True)
    print(f"Base dir: {base_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
