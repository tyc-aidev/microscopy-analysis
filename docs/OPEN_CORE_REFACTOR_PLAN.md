# Open-Core Refactor Plan

**Status:** Plan (approved design: [ENTERPRISE_SAAS_DESIGN.md](ENTERPRISE_SAAS_DESIGN.md), merged in [#43](https://github.com/tyc-aidev/microscopy-analysis/pull/43))  
**Objective:** Align this repo with the §19 open-core strategy (wave **W0 — Open foundation**, prep for **W1 — Lab edition**) and close the repo-actionable subset of the G1–G28 gap register (§15).

**Naming:** `microseg` is the placeholder from design C7 (brand risk). Package renames land in one phase (R4) so churn happens once, after the layout is proven.

---

## 1. Where the repo is vs where W0 needs it

| W0 deliverable (§19.6) | Current state | Delta |
|---|---|---|
| `microseg-domain` library | Split across `src/microscopy_analysis/{data,eval,models}` and `explorer/lib/{masks,index,coco,stats}` — two parallel implementations of pairing/mask logic | Merge into one pure library, no torch/streamlit imports |
| CLI | `scripts/*.py` ad-hoc entrypoints | Single `microseg` CLI (train, evaluate, qc, matrix) |
| napari plugin v0 | None | New package; layer contract from design §5.2 |
| Schemas (ExperimentSpec, layer contract) | Implicit in `train/config.py` + YAML files | Versioned JSON Schema, validated on load |
| Public benchmark harness | `orchestration/matrix.py` + `paper/target_metrics.csv` | Runnable `microseg bench` with published table output |

Structural problem to fix first: **`explorer/lib` and `src/microscopy_analysis` duplicate domain logic** (mask decoding, dataset indexing, pairing rules). Every gap fix would otherwise be done twice.

---

## 2. Refactor phases

Each phase is a separate PR, keeps tests green (`pytest tests/ -q`), and does not break `streamlit run explorer/app.py` or `scripts/train.py`.

### R0 — Domain extraction (unblocks everything)

Create `src/microseg_domain/` (pure Python: Pillow, numpy, PyYAML only — no torch, no streamlit):

```
microseg_domain/
  pairing.py        # Super `_mask.tif` + EBC same-name rules (from data/dataset_adapter.py + explorer/lib/index.py)
  masks.py          # RGB/index decode, class palettes (merge explorer/lib/masks.py + data/segmentation_dataset.py logic)
  taxonomy.py       # G3: Taxonomy type (classes, colors, encoding) — replaces hardcoded Super/EBC constants
  calibration.py    # G27: µm_per_px carrier + unit conversions (new, small)
  metrics.py        # IoU@0.5 etc. — numpy port so it works without torch (from eval/metrics.py)
  digests.py        # G8/G9 foundation: content digests for dataset snapshots + eval splits
  coco.py           # instance-seg parsing (from explorer/lib/coco.py)
```

- `explorer/lib` and `microscopy_analysis` become thin adapters over this package; delete duplicated logic.
- **Verify:** existing tests pass unchanged; add unit tests per module; explorer pages render identically (manual smoke).
- **Gaps closed:** G3 (taxonomy as data, not constants), G27 (calibration primitive), groundwork for G8/G9.

### R1 — Reproducibility contracts (G8, G9, schema)

- `ExperimentSpec` JSON Schema (versioned, `spec_version` field) generated from `train/config.py`; YAML configs validate against it on load. Existing `configs/experiments/*.yaml` unchanged on disk — loader canonicalizes.
- Record per-run: `dataset_digest`, `eval_split_digest`, spec hash, `micronet_version` → written into `results/<run>/manifest.json`.
- Trainer refuses to compare/aggregate runs whose eval digests differ (G9 fail-closed).
- **Verify:** new tests for digest stability (same files → same digest; any tile change → new digest); smoke test still passes (`scripts/smoke_test.py`).
- **Gaps closed:** G8 (repo-scale: immutable snapshot digest, not yet server versioning), G9.

### R2 — CLI + benchmark harness (W0 public face)

- `microseg` CLI (argparse or click, installed via `pyproject.toml [project.scripts]`):
  - `microseg train --config …` (wraps `scripts/train.py`)
  - `microseg qc --dataset …` (G2-lite: pairing + taxonomy + calibration checks, blocking exit code)
  - `microseg matrix --spec …` (wraps `orchestration/matrix.py`; adds G12-lite aggregate mean±std output and G13-lite resume-from-checkpoint)
  - `microseg bench` — runs the 7-benchmark harness, emits table vs `paper/target_metrics.csv` (§19.2 credibility engine)
- `scripts/*.py` become shims calling the CLI (keep AGENTS.md commands working).
- **Verify:** `RUN_SLOW=1` pipeline test; CLI smoke in CI-less fashion via pytest subprocess tests.
- **Gaps closed:** G2 (QC as a blocking command), G12/G13 (repo-scale), bench harness shipped.

### R3 — napari plugin v0

New package `src/microseg_napari/` (npe2), depending only on `microseg_domain`:

- Reader: open a benchmark tile → layers `image` / `gt` (taxonomy colors, µm scale bar from calibration).
- Prediction layer: load a run's prediction panel source masks for side-by-side.
- Writer v0: save edited Labels layer as a **new snapshot** (content-addressed, never overwrites — G8 discipline).
- Ships from this repo initially (`pip install microseg-napari`); split to its own repo when the napari-hub listing lands.
- **Verify:** plugin loads in headless napari (`napari --info` + pytest with `napari[testing]`); round-trip test: edit → save → digest changes, original intact.
- **Gaps closed:** G7 (scientific edit path, v0).

### R4 — Naming + packaging split (last, single churn)

- Decide final brand (design C7 blocker) — then rename `microscopy_analysis` → final name in one PR; `pyproject.toml` grows three distributable targets: `microseg-domain` (Apache-2.0), `microseg-napari` (BSD-3), repro/training extras.
- Add `LICENSE` files per package boundary + NASA MIT attribution in model-zoo-facing docs (§19.7).
- Explorer stays repo-internal (design: Streamlit = prototype surface, not a product).
- **Verify:** `uv pip install -e .` variants; imports; full test suite.

---

## 3. Gap triage — repo-actionable vs deferred

| Repo-actionable now (this plan) | Deferred to W1+ server (not this repo yet) |
|---|---|
| G2 QC blocking (R2), G3 taxonomy (R0), G7 edit path v0 (R3), G8/G9 digests (R1), G12/G13 matrix aggregate + resume (R2), G27 calibration (R0) | G1 upload sessions, G4 live telemetry, G5 share links, G6 review queue, G10 Notify, G11 fair-share, G14 cost estimate, G15–G18 gates/evidence, G19–G20 automations/ops, G21–G22 agent tools, G23–G25 classification/air-gap, G26 Sample entity, G28 measurement jobs |

Deferred gaps need a server + database; per §19.6 they belong to the lab-edition (W1) and later waves and should not be faked with files in this repo. G26/G28 metadata *fields* (sample id, µm/px) are carried in R0 types so W1 doesn't require a schema break.

---

## 4. Sequencing and exit criteria

```
R0 domain extract ──► R1 contracts ──► R2 CLI/bench ──► R3 napari ──► R4 rename/split
```

| Phase | Exit criterion |
|---|---|
| R0 | Zero duplicated pairing/mask logic between `explorer/lib` and training stack; tests green |
| R1 | Every new run writes `manifest.json` with all four digests; cross-digest compare fails closed |
| R2 | `microseg bench` reproduces current baseline table from a clean checkout + downloaded data |
| R3 | External napari user can open a tile with correct colors/scale and save a non-destructive edit |
| R4 | `pip install microseg-domain` works standalone; licenses in place; W0 announceable |

Risks: R0 touches the most files (regression risk in explorer) — mitigate by keeping `explorer/lib` module names as re-export shims for one phase. R3 adds a Qt/napari dev dependency — keep it an optional extra so CI and the CPU VM never need Qt.
