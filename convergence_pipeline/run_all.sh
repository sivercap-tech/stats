#!/usr/bin/env bash
# End-to-end convergence pipeline (Промпт_конвергенция_v2 §12/§14).
# Usage:
#   ./run_all.sh            # full run
#   ./run_all.sh --smoke    # fast pass: fewer perms/contexts, subset pairs
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
SMOKE=""
C2ST_ARGS=""
MLM_ARGS=""
if [[ "${1:-}" == "--smoke" ]]; then
  SMOKE="--limit 60000"
  C2ST_ARGS="--n-perm 50 --n-boot 15 --max-per-class 600 --pairs мигрант:таджик,мигрант:узбек,мигрант:американец,мигрант:пенсионер"
  MLM_ARGS="--max-contexts 120 --n-boot 15"
fi

echo "== 00 build corpus =="      ; $PY scripts/00_build_corpus.py
echo "== 01 extract occurrences ==" ; $PY scripts/01_extract_occurrences.py $SMOKE
echo "== 02 embed contexts =="     ; $PY scripts/02_embed_contexts.py $SMOKE
echo "== 03 discovery clustering ==" ; $PY scripts/03_discovery_clustering.py
echo "== 04 c2st =="               ; $PY scripts/04_c2st_distinguishability.py $C2ST_ARGS
echo "== 05 mlm substitution =="   ; $PY scripts/05_mlm_substitution.py $MLM_ARGS
echo "== 06 keyness + jsd =="      ; $PY scripts/06_stats_keyness_jsd.py
echo "== 07 did effects =="        ; $PY scripts/07_did_effects.py
echo "== 08 figures =="            ; $PY scripts/08_make_figures.py
echo "== 09 report =="             ; $PY scripts/09_write_report.py
echo "== DONE -> outputs/reports/convergence_pipeline_report.md =="
