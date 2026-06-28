# Convergence pipeline

Reproducible pipeline for testing **distinguishability** and **directed
substitutability** of migration-related categories in Russian-language YouTube
comments — without reducing convergence to mere context similarity.
Implements `Промпт_конвергенция_v2.md`.

## Core idea
- Embedding similarity is **not** convergence.
- **C2ST** measures distinguishability (group-aware CV; significance vs a
  permutation null, not vs 0.5).
- **MLM substitution** measures directed substitutability (length-normalized
  pseudo-log-likelihood over subwords).
- **Keyness/JSD** explain distributional change and control for shared context.
- A convergence-like pattern is claimed **only** when distinguishability falls,
  directed substitutability rises, the effect beats controls (slope outside the
  control band), and keyness/JSD show interpretable change — all vs their
  null/control bands with multiplicity correction.
- **Observations are not independent** — every CV split and CI is group-aware by
  `video_id` (fallback `channel_id`/`doc_id`).

## Layout
```
config/         categories.yml, run_config.yml
data/           corpus.csv (built by stage 00)
scripts/        00..09 stages + utils/{common,grouping,morph,pll}.py
outputs/        occurrences/ embeddings/ discovery/ c2st/ mlm_substitution/
                stats/ effects/ figures/ reports/ logs/  + run_config.json
```

## Run
```bash
# from repo root, with the project .venv active
cd convergence_pipeline
./run_all.sh            # full
./run_all.sh --smoke    # fast sanity pass
```
Or stage by stage, e.g. `python scripts/04_c2st_distinguishability.py --n-perm 200`.

## Stages
| # | script | output |
|---|--------|--------|
| 00 | build_corpus | `data/corpus.csv` |
| 01 | extract_occurrences | `outputs/occurrences/category_occurrences.csv` |
| 02 | embed_contexts | `outputs/embeddings/context_embeddings.npy` |
| 03 | discovery_clustering | `outputs/discovery/*` |
| 04 | c2st_distinguishability | `outputs/c2st/c2st_results.csv` |
| 05 | mlm_substitution | `outputs/mlm_substitution/mlm_substitution_results.csv` |
| 06 | stats_keyness_jsd | `outputs/stats/{keyness,jsd}_results.csv` |
| 07 | did_effects | `outputs/effects/did_effects.csv` |
| 08 | make_figures | `outputs/figures/*.png` |
| 09 | write_report | `outputs/reports/convergence_pipeline_report.md` |

## Key knobs (`config/run_config.yml`)
- `periods`, `yearly` — time windows.
- `min_n_c2st` (300, else forced PCA), `min_n_mlm`/`min_n_keyness` (100, CI required).
- `c2st.{pca_components,n_splits,n_boot,n_perm,ngram_channel}`.
- `mlm.{model,base_model,adapted_model_path,directions,control_replacements}`.
- `did.{target_pairs,control_pairs}`, `multiplicity_method`.

Every stage appends its resolved parameters to `outputs/run_config.json`.

## Notes / validity
- Target word is masked in **both** C2ST channels (`[TARGET]`).
- PCA is fit on **train only** within each GroupKFold fold (sklearn Pipeline).
- Permutation null `n_perm ≥ 200`; bootstrap `n_boot ≥ 30`; seeds fixed.
- MLM candidate forms are inflected to the original occurrence's case/number
  (morphology mandatory); multi-subword candidates scored via length-normalized
  PLL; catastrophic tokenization (> `max_subwords`) is flagged.
- Multiplicity correction (Holm) inside the primary family
  (мигрант–{таджик,узбек,казах}).
- This corpus has no 2012–2017 data; the temporal axis rests on
  2018–2020 / 2021–2023 / 2024–2026. Claims are correlational, not causal.
```
