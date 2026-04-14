# YouTube Migration Parser

Небольшой Python-проект для сбора YouTube-комментариев по теме миграции в России.

Скрипт помогает собрать корпус комментариев для дальнейшей фильтрации и анализа через ваш ML- или LLM-пайплайн.

Он специально настроен под эффективное использование YouTube API quota:

- дорогой `search.list` расходуется дозированно;
- deep paging по слабым запросам останавливается адаптивно;
- вместо мертвых страниц поиск переключается на новые branch'и по `query/order/time window`;
- видео ищутся по нескольким порядкам выдачи, чтобы уменьшить повторы;
- комментарии качаются по кругу между видео, а не выжигаются на одном ролике;
- часть квоты можно оставить в резерве.

## Что делает

1. Ищет YouTube-видео по запросам вроде `мигранты в россии`.
2. Получает метаданные роликов.
3. Выгружает комментарии верхнего уровня и, при желании, ответы.
4. Распределяет квоту между поиском и комментариями.
5. Качает комментарии по `round-robin`, чтобы собрать максимум видео и максимум комментариев в рамках лимита.
6. Сохраняет сырые результаты в `CSV` и сводку в `JSON`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Нужен ключ YouTube Data API v3:

```bash
export YOUTUBE_API_KEY="ваш_ключ"
```

## Live Dashboard

Локальная веб-панель показывает:

- сколько видео и комментариев уже собрано;
- суммарный `api_reported_comment_count`;
- покрытие по комментариям;
- расход квоты;
- причины остановки по видео;
- топ роликов и статистику по запросам.

Запуск:

```bash
python3 dashboard_server.py
```

После этого откройте:

```text
http://127.0.0.1:8008
```

Панель автоматически перечитывает `output_*` папки каждые 5 секунд и обновляет цифры.

## GitHub Pages Dashboard

Для статической публикации на GitHub Pages есть отдельный экспорт в `docs/dashboard_data.json`.

1. Сгенерируйте данные:

```bash
python3 export_dashboard_data.py
```

2. Это обновит:

- [docs/index.html](/Users/sanzarajtzanov/Downloads/VKR/2025%20%D0%B3%D0%BE%D0%B4%20%D0%9F%D0%A0%D0%9E%D0%95%D0%9A%D0%A2%D0%AB/LLM/llm%20paser/docs/index.html)
- [docs/dashboard_data.json](/Users/sanzarajtzanov/Downloads/VKR/2025%20%D0%B3%D0%BE%D0%B4%20%D0%9F%D0%A0%D0%9E%D0%95%D0%9A%D0%A2%D0%AB/LLM/llm%20paser/docs/dashboard_data.json)

3. Запушьте репозиторий на GitHub.
4. В `Settings -> Pages` выберите публикацию из папки `docs/`.

Это будет не real-time сайт, а статическая витрина, которая обновляется после каждого нового экспорта.

## Запуск

Базовый запуск:

```bash
python3 youtube_migration_parser.py
```

Классификация уже найденных видео через LLM:

```bash
export OPENAI_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider openai \
  --input output_2023_2026/youtube_videos.csv \
  --output output_2023_2026/youtube_videos_classified.csv
```

Для больших прогонов через OpenAI выгоднее использовать Batch API со скидкой:

```bash
export OPENAI_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider openai \
  --mode batch-prepare \
  --input output_2023_2026/youtube_videos.csv \
  --batch-input output_2023_2026/openai_batch_requests.jsonl \
  --batch-metadata output_2023_2026/openai_batch_requests.meta.json
```

```bash
python3 classify_youtube_videos.py \
  --provider openai \
  --mode batch-submit \
  --batch-input output_2023_2026/openai_batch_requests.jsonl
```

После этого скрипт выведет `batch id`. Проверка статуса:

```bash
python3 classify_youtube_videos.py \
  --provider openai \
  --mode batch-status \
  --batch-id batch_...
```

Когда batch завершится, скачивание результатов:

```bash
python3 classify_youtube_videos.py \
  --provider openai \
  --mode batch-download \
  --batch-id batch_... \
  --batch-metadata output_2023_2026/openai_batch_requests.meta.json \
  --output output_2023_2026/youtube_videos_classified_openai_batch.csv
```

Аналогичный batch workflow теперь доступен и для Gemini, и для Anthropic:

```bash
export GEMINI_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider gemini \
  --mode batch-prepare \
  --input output_2023_2026/youtube_videos.csv \
  --batch-input output_2023_2026/gemini_batch_requests.jsonl \
  --batch-metadata output_2023_2026/gemini_batch_requests.meta.json

python3 classify_youtube_videos.py \
  --provider gemini \
  --mode batch-submit \
  --batch-input output_2023_2026/gemini_batch_requests.jsonl

python3 classify_youtube_videos.py \
  --provider gemini \
  --mode batch-status \
  --batch-id batches/...

python3 classify_youtube_videos.py \
  --provider gemini \
  --mode batch-download \
  --batch-id batches/... \
  --batch-metadata output_2023_2026/gemini_batch_requests.meta.json \
  --output output_2023_2026/youtube_videos_classified_gemini_batch.csv
```

```bash
export ANTHROPIC_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider anthropic \
  --mode batch-prepare \
  --input output_2023_2026/youtube_videos.csv \
  --batch-input output_2023_2026/anthropic_batch_requests.jsonl \
  --batch-metadata output_2023_2026/anthropic_batch_requests.meta.json

python3 classify_youtube_videos.py \
  --provider anthropic \
  --mode batch-submit \
  --batch-input output_2023_2026/anthropic_batch_requests.jsonl

python3 classify_youtube_videos.py \
  --provider anthropic \
  --mode batch-status \
  --batch-id msgbatch_...

python3 classify_youtube_videos.py \
  --provider anthropic \
  --mode batch-download \
  --batch-id msgbatch_... \
  --batch-metadata output_2023_2026/anthropic_batch_requests.meta.json \
  --output output_2023_2026/youtube_videos_classified_anthropic_batch.csv
```

Для сравнения моделей можно запускать тот же скрипт через Gemini и Anthropic:

```bash
export GEMINI_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider gemini \
  --model gemini-2.5-flash \
  --input output_2023_2026/youtube_videos.csv \
  --output output_2023_2026/youtube_videos_classified_gemini.csv
```

```bash
export ANTHROPIC_API_KEY="ваш_ключ"
python3 classify_youtube_videos.py \
  --provider anthropic \
  --model claude-3-5-haiku-latest \
  --input output_2023_2026/youtube_videos.csv \
  --output output_2023_2026/youtube_videos_classified_anthropic.csv
```

Скрипт отправляет `title`, `description`, `channel_title` и другие метаданные в модель, валидирует строгий JSON-ответ и добавляет поля `provider`, `model`, `decision`, `passes_filter`, `topic_centrality`, `geographic_context`, `object_type`, `confidence`, `reason`.

Режим под квоту `10 000`, когда нужно собрать максимум видео и комментариев:

```bash
python3 youtube_migration_parser.py \
  --query-file queries.txt \
  --published-after "2023-01-01T00:00:00Z" \
  --search-order relevance \
  --search-order date \
  --max-videos-per-query 250 \
  --max-search-pages-per-query 4 \
  --max-comments-per-video 500 \
  --search-quota-share 0.35 \
  --quota-reserve 150 \
  --output-dir output_2023_2026
```

Адаптивный поиск только новых видео без комментариев:

```bash
python3 youtube_migration_parser.py \
  --query-file queries.txt \
  --published-after "2020-01-01T00:00:00Z" \
  --search-order date \
  --max-search-pages-per-query 4 \
  --min-new-unique-for-deep-page 5 \
  --max-duplicate-ratio-for-deep-page 0.9 \
  --time-slice-mode year \
  --skip-comments \
  --output-dir output_search_adaptive
```

Dry-run плана поиска без API-вызовов:

```bash
python3 youtube_migration_parser.py \
  --query-file queries_2019.txt \
  --published-after "2019-01-01T00:00:00Z" \
  --published-before "2019-12-31T23:59:59Z" \
  --search-order date \
  --time-slice-mode quarter \
  --dry-run-search-plan \
  --output-dir output_plan_preview
```

Продолжение уже собранного набора видео после сброса дневной квоты:

```bash
python3 youtube_migration_parser.py \
  --resume-from-dir output_2023_2026 \
  --exclude-video-ids-file excluded_video_ids.txt \
  --max-comments-per-video 1000 \
  --quota-reserve 150
```

Если прошлый запуск еще не сохранял `resume_state.json`, скрипт сможет продолжить и без него, но ему придется частично повторно пройти уже скачанные страницы комментариев, чтобы добраться до следующей страницы. После этого запуска `resume_state.json` появится, и дальнейшие продолжения будут заметно эффективнее.

## Adaptive Search

Теперь единица поиска в скрипте это не просто `query -> pages`, а branch:

- `query_variant`
- `order`

## GitHub Pages

Статический сайт публикуется из папки `docs/`.

Что уже подготовлено:

- `docs/index.html` — страница парсера
- `docs/benchmarks.html` — отдельная страница benchmark-ов
- `.github/workflows/deploy-pages.yml` — автодеплой на GitHub Pages
- `docs/.nojekyll` — отключает Jekyll-обработку

Перед публикацией положите нужные benchmark CSV в `selected_benchmarks/`.

Локальная сборка JSON:

```bash
python3 export_dashboard_data.py --base-dir . --benchmark-dir selected_benchmarks --output docs/dashboard_data.json
```

Дальше на GitHub:

1. Создайте GitHub-репозиторий и запушьте проект в ветку `main` или `master`.
2. В репозитории откройте `Settings -> Pages`.
3. В `Source` выберите `GitHub Actions`.
4. После push workflow сам пересоберет `docs/dashboard_data.json` и опубликует сайт.

После деплоя будут доступны:

- `/` — parser dashboard
- `/benchmarks.html` — benchmark dashboard
- `time_window`

По каждому branch'у скрипт считает продуктивность страницы и сам решает, стоит ли идти глубже:

- если на странице 1 `new_unique_count == 0`, branch останавливается;
- если на странице 1 мало новых видео и почти все результаты дубли, branch останавливается;
- если страница продуктивна, branch получает следующую страницу;
- если branch умирает рано, скрипт может попробовать:
  - другой `order`,
  - более узкое `time window`,
  - синонимичные запросы из встроенных packs,
  - опционально branch по `channelId`.

Новые флаги:

- `--min-new-unique-for-deep-page` — минимум новых уникальных видео для deep paging.
- `--max-duplicate-ratio-for-deep-page` — максимальная доля дублей, после которой deep paging останавливается.
- `--time-slice-mode [none|year|quarter|month]` — разбиение большого временного окна на куски.
- `--enable-query-expansion` / `--disable-query-expansion` — включение или выключение adaptive expansion.
- `--enable-channel-expansion` — экспериментальное расширение по каналам найденных видео.
- `--dry-run-search-plan` — построить план branch'ей без вызова API.

Новые артефакты в `output_dir`:

- `search_branch_log.jsonl`
- `search_branch_log.csv`

Они содержат метрики по каждой запрошенной странице branch'а:

- `query`
- `order`
- `published_after`
- `published_before`
- `page`
- `results_count`
- `new_unique_count`
- `duplicate_count`
- `duplicate_ratio`
- `relevant_count_after_filter`
- `stopped_reason`
- `elapsed_time`
- `quota_estimate`
- `branch_source`
- `branch_depth`
- `channel_id`
- `continued_to_next_page`

Пример `queries.txt`:

```text
мигранты в россии
миграция в россии
нелегальные мигранты россия
отношение к мигрантам в россии
мигранты москва
мигранты спб
```

Готовый набор запросов для старта уже добавлен в [queries.txt](/Users/sanzarajtzanov/Downloads/VKR/2025%20%D0%B3%D0%BE%D0%B4%20%D0%9F%D0%A0%D0%9E%D0%95%D0%9A%D0%A2%D0%AB/LLM/llm%20paser/queries.txt).

## Как тратится квота

Базовые стоимости YouTube Data API:

- `search.list` = `100` units;
- `videos.list` = `1` unit;
- `commentThreads.list` = `1` unit.

Из-за этого поиск намного дороже комментариев. Поэтому логика такая:

1. Скрипт тратит только часть квоты на поиск видео.
2. Потом почти весь оставшийся бюджет уходит на скачивание комментариев.
3. Комментарии качаются страницами по кругу между всеми видео, чтобы не потерять охват по роликам.

Главные параметры:

- `--search-quota-share` — какую долю доступной квоты отдать на поиск;
- `--quota-reserve` — сколько units не трогать вообще;
- `--max-videos-per-query` — сколько уникальных видео собирать по каждому запросу;
- `--max-search-pages-per-query` — насколько глубоко уходить в выдачу каждого запроса;
- `--max-comments-per-video` — потолок комментариев на одно видео.
- `--skip-comments` — полностью отключить скачивание комментариев и использовать запуск только для поиска новых видео.
- `--resume-from-dir` — продолжить скачивание комментариев по уже найденному списку видео без нового поиска.
- `--exclude-video-ids-file` — файл со списком `video_id`, которые нужно исключить и больше не парсить.
- `--exclude-known-videos-from` — папка с прошлым `output`, из которой нужно автоматически исключить все уже найденные `video_id`.

## Результаты

Скрипт создает:

- `output/youtube_videos.csv` — список найденных видео;
- `output/youtube_comments.csv` — сырые комментарии;
- `output/video_comment_stats.csv` — сколько комментариев у видео заявлено API и сколько реально скачано в текущем запуске;
- `output/summary.json` — агрегированная сводка.

Ключевые поля в `youtube_comments.csv`:

- `text` — текст комментария;
- `video_id` — идентификатор видео;
- `thread_id` — идентификатор треда комментария;
- `comment_id` — идентификатор комментария;
- `author_name` — имя автора комментария;
- `published_at` — дата публикации комментария.

Ключевые поля в `video_comment_stats.csv`:

- `api_reported_comment_count` — сколько комментариев по видео сообщает YouTube API;
- `estimated_downloadable_in_run` — сколько комментариев можно было скачать в рамках текущего лимита `--max-comments-per-video`;
- `downloaded_comment_count` — сколько комментариев реально сохранено;
- `comment_page_requests` — сколько раз вызывался `commentThreads.list` для этого видео;
- `download_coverage_vs_api_reported` — доля скачанного от общего числа, которое сообщает API.

В `summary.json` теперь также есть:

- `duplicate_video_hits_skipped` — сколько повторных роликов было отброшено между запросами;
- `excluded_video_ids_count` — сколько `video_id` было подано в стоп-лист;
- `excluded_video_hits_skipped` — сколько попаданий в стоп-лист было отфильтровано;
- `quota_estimate` — оценка потраченных и оставшихся quota units;
- `query_stats` — статистика по каждому запросу;
- `search_strategy` — параметры, с которыми был запущен сбор.
- `new_comments_downloaded_this_run` — сколько новых комментариев скачано именно в текущем запуске.

Формат `excluded_video_ids.txt`:

```text
_SvvKcX3FVo
rRMODBZTvoE
cYrq3GnKjkE
```

Пример поиска только новых видео, не включая уже собранный корпус:

```bash
python3 youtube_migration_parser.py \
  --query-file queries.txt \
  --exclude-video-ids-file excluded_video_ids.txt \
  --exclude-known-videos-from output_2023_2026 \
  --published-after "2020-01-01T00:00:00Z" \
  --search-order relevance \
  --search-order date \
  --max-videos-per-query 200 \
  --max-search-pages-per-query 1 \
  --skip-comments \
  --search-quota-share 0.24 \
  --quota-reserve 150 \
  --output-dir output_2020_2026_search_only
```

## Важно

- Скрипт использует только публичные данные YouTube API.
- Квота считается оценочно по стандартной стоимости методов: `search=100`, `videos=1`, `commentThreads=1`.
- Для академической работы лучше отдельно валидировать выборку и затем применять ваш ML/LLM-фильтр поверх сырых комментариев.
