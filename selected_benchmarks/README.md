# Selected Benchmarks

Складывайте сюда только те benchmark CSV, которые хотите показать на сайте.

Пример запуска экспорта только по этой папке:

```bash
python3 export_dashboard_data.py --base-dir . --benchmark-dir selected_benchmarks --output docs/dashboard_data.json
```

Если нужно сразу запустить локальный сервер:

```bash
python3 export_dashboard_data.py --base-dir . --benchmark-dir selected_benchmarks --output docs/dashboard_data.json && python3 dashboard_server.py
```
