# Data release

This folder holds the evaluation items and the model outputs from which the paper's analyses are computed, and the training items of the reported designs. With it, the analysis scripts listed in the main README (*Paper results map*) run without a GPU, model weights or images; the one exception is the probe analysis (see [Re-running the analyses](#re-running-the-analyses)).

**Not included:** images (CLEVR, COCO 2017 and the COCO images used by Visual Haystacks are third-party data; see [Image sources and licenses](#image-sources-and-licenses)), and model weights (base models and the trained LoRA adapters `lora.pt`).

## Contents

The layout mirrors the project: `data/<set>/eval_requests.jsonl.gz`, the training files under `data/{s1,e3,p1}/`, and `outputs/s1/runs/<run>/<file>`. Every `.jsonl` file is gzip-compressed (`.jsonl.gz`). After decompression, each file is identical to the one the analyses and the training runs used, except for image paths (see [Image paths](#image-paths)). `MANIFEST.tsv` lists every file with its line count, size, the SHA-256 of its uncompressed content, the scripts that read it, and, for training files, the runs trained on it.

| Files | Count | Size (compressed) |
|---|---:|---:|
| Evaluation items, `data/*/eval_requests.jsonl.gz` | 7 | 3.7 MB |
| Training items and own-fact targets, `data/{s1,e3,p1}/train_*.jsonl.gz`, `data/{s1,e3}/teacher_qwen3vl_8b/teacher.jsonl.gz` | 5 + 2 | 4.0 MB |
| Held-out image list, `data/sealed_image_ids.json` (read by `p1_build.py`) | 1 | 0.07 MB |
| Evaluation grid, direct answers, `eval_e3_logit.jsonl.gz` | 52 | 25.7 MB |
| Evaluation grid, stated protocol, `eval_e3_gen.jsonl.gz` | 23 | 5.2 MB |
| In-context readings and text facts, `eval_e3dx_logit.jsonl.gz` | 6 | 3.2 MB |
| Teacher-forced facts, `eval_e3force.jsonl.gz` | 5 | 1.6 MB |
| Untrained predicates, `eval_e3ops_{logit,gen}.jsonl.gz` | 7 + 6 | 1.6 MB |
| Held-out images, `eval_sealed_e3_logit.jsonl.gz` | 19 | 4.6 MB |
| Larger zero-shot models, `eval_p5e3_logit.jsonl.gz` | 3 | 0.3 MB |
| Visual Haystacks, `eval_p5vhs_logit.jsonl.gz` | 15 | 2.1 MB |
| Two-image evaluation set, `eval_{logit,gen}.jsonl.gz` (read by `e3_posthoc.py` only) | 4 + 4 | 6.2 MB |
| Training metadata, `train_meta.json`, `train_log.jsonl.gz` | 49 + 49 | 0.2 MB |
| Completeness markers, `eval_e3_done` (empty; `p7_analyze.py` checks for them) | 28 | 0 |
| **Total** (285 data files) | | **58.4 MB** |

### Item files

| File | Lines | Content | Read by |
|---|---:|---|---|
| `data/e3/eval_requests.jsonl.gz` | 27,744 | Evaluation grid: 24 image groups (12 CLEVR, 12 COCO), n = 2 to 6, every rotation, all set predicates, both protocols; plus 288 isolated single-image readings | most analyses |
| `data/e3dx/eval_requests.jsonl.gz` | 18,048 | In-context readings (`dx_ctx`) and correct facts stated as text without images (`dx_text`) | `dx_e3_analyze.py`, `fig_cells.py`, `fig_example.py` |
| `data/e3ops/eval_requests.jsonl.gz` | 9,072 | Untrained predicates on the evaluation grid | `dx_ops_analyze.py` |
| `data/sealed_e3/eval_requests.jsonl.gz` | 13,872 | Held-out image groups (12), same structure as the grid | `p4_analyze.py` |
| `data/p5e3/eval_requests.jsonl.gz` | 3,024 | Grid subset scored by the larger zero-shot models | `p5_analyze.py` |
| `data/p5vhs/eval_requests.jsonl.gz` | 3,980 | Visual Haystacks, single needle, five images, needle rotated through slots 1 to 5 (796 questions) | `p5_analyze.py`, `p5b_posthoc.py` |
| `data/s1/eval_requests.jsonl.gz` | 55,460 | Two-image evaluation set of the first training stage | `e3_posthoc.py` |

### Training items

Each design was trained on one item file (`scripts/s1_train.py --items`); the own-fact designs also read targets from a teacher file (`--teacher-dir`). The same file serves every family and seed of a design: the seed only sets the item order during training. Each file is therefore released once; the runs trained on it are listed in `MANIFEST.tsv` (column `train_runs`), from the runs' `train_meta.json`.

| File | Lines | Designs (paper) | Runs |
|---|---:|---|---|
| `data/s1/train_items.jsonl.gz` | 11,900 | 2-img (`A`); 2-img, gold facts (`D`); 2-img, own facts (`Dself`) | `A`, `ivA`, `gmA` (seeds 1–3); `D`, `Dself` (seeds 1–2) |
| `data/e3/train_23.jsonl.gz` | 11,600 | 2+3-img (`A23`); 2+3-img, own facts (`Dself23`, `Dself23p`) | `A23`, `ivA23`, `gmA23` (seeds 1–3); `Dself23`, `Dself23p` (seeds 1–2) |
| `data/p1/train_3edge.jsonl.gz` | 11,600 | 2+3 edge-decisive (`A3edge`) | `A3edge`, `ivA3edge`, `gmA3edge` (seeds 1–3) |
| `data/p1/train_24.jsonl.gz` | 11,600 | 2+4-img (`A24`) | `A24` (seeds 1–2) |
| `data/p1/train_23q.jsonl.gz` | 11,600 | 2+3 (1/8) (`A23q`) | `A23q` (seeds 1–2) |
| `data/s1/teacher_qwen3vl_8b/teacher.jsonl.gz` | 11,900 | Own-fact targets for `Dself` | `Dself` (seeds 1–2) |
| `data/e3/teacher_qwen3vl_8b/teacher.jsonl.gz` | 17,696 | Own-fact targets for `Dself23`, `Dself23p` | `Dself23`, `Dself23p`, `Dselfclevr` (seeds 1–2) |

`data/s1/train_items.jsonl` also holds 300 development items (`split` = `dev`); `s1_train.py` trains on the 11,600 items with `split` = `train`. The further designs that enter only the pooled statistics of `e3_analyze.py` and `e3_posthoc.py` are listed in `MANIFEST.tsv` where they share a released file (`B` and `C3` used the two-image file, `C3` also the first teacher file, `Dselfclevr` the second); the item files of `Aall`, `Aclevr` and `Dselfclevr` are not included.

### Runs

Run names follow the main README (*Run names ↔ paper designs*): prefix `iv` = InternVL3.5-8B, `gm` = Gemma-3-12B, no prefix = Qwen3-VL-8B; `_s<k>` = training seed.

| Runs | Used for |
|---|---|
| `base`, `ivbase`, `gmbase` | Off-the-shelf models |
| `A`, `A23`, `A3edge` (all three families, seeds 1–3) | Coverage designs; seed 3 is used by `p7_analyze.py` only |
| `A24`, `A23q` (seeds 1–2) | 2+4-img and 2+3 (1/8) designs |
| `D`, `Dself`, `Dself23`, `Dself23p` (seeds 1–2) | Stated-fact supervision (gold facts; own facts; own facts on 2+3-img items; the same with the answer target computed from the model's own readings) |
| `Aall`, `Aclevr`, `B`, `C3`, `Dselfclevr` (seeds 1–2) | Further designs pooled in `e3_analyze.py` and `e3_posthoc.py`: all two-image operators, CLEVR-only items, four-view distillation, label-free distillation from the model's own per-image readings, own facts on CLEVR-only items |
| `L_qwen32`, `L_gemma27`, `L_mistral24` | Qwen3-VL-32B, Gemma-3-27B and Mistral-Small-3.2-24B, zero-shot |

Only the files that an analysis reads are included for each run, so not every run has every file.

## File formats

All `.jsonl` files hold one JSON object per line. Evaluation items and model outputs are joined by `rid`; training items and own-fact targets by `item_id`.

**Items** (`data/*/eval_requests.jsonl`):

- `rid`: request id; `set`: subset (`e3_grid`, `e3_single`, `dx_ctx`, `dx_text`, `e3ops`, `vhs`, `ev_main`, `ev_3img`, `ev_tmpl`, `ev_single`, `ev_text`); `mode`: `logit` (first-token Yes/No score) or `gen` (stated protocol, generated text).
- `segments`: the model input as a list of `["text", <string>]` and `["image", <path>]` entries in input order.
- `cands`, `sems`: answer candidates for the first token and their meanings.
- Grid items: `source` (`clevr` or `coco`), `group` (image group), `descriptor` (target), `predicate` (`ALL`, `ANY`, `ONE`, `NONE`, `ATLEAST2`; untrained predicates in `e3ops`), `n` (number of images), `pattern` and `rot` (arrangement and its rotation), `vals` (per-slot fact: 1 = the image contains the target), `answer` (truth), `image_ids` (file names in slot order), `template`, `block`.
- Single-image readings: `image_id`, `value` (the image's fact); `dx_ctx` items also carry `slot` (the image asked about); `dx_text` items carry `grid_rid` (the grid item they mirror).
- Visual Haystacks: `item_id` (question id), `slot` (needle position), `needle`, `target`, `answer`, `image_ids`.
- Two-image set: `pair_id` or `trip_id`, `predicate`, `vals`, `answer`, `image_ids`.

**Training items** (`data/{s1,e3,p1}/train_*.jsonl`): one training item per line: `item_id`, `split`, `source`, `block` (`presence` or `count`), `descriptor` and `phrase` (target), `predicate`, facts (`v1`, `v2` for two-image items; `vals` in slot order; `n` for multi-image items), `answer`, `template`, `question` (absent in `data/s1/train_items.jsonl`, where the question is rendered from `predicate`, `phrase` and `template`), `paths` (image paths in slot order), `image_ids`, `pair_id` (two-image items), and `p_yes` (two-image items: exact conditional P(Yes) for the four partial views, the targets of design `B`). `s1_train.py` builds the model input from `paths` and the question, so restoring with `--images-root` (below) also prefixes these paths.

**Own-fact targets** (`teacher.jsonl`): `item_id`, `read` (the model's isolated per-image readings, which `Dself` designs state as facts), `p_yes` (the frozen model's P(Yes) when these readings are stated before the question, the answer target), `mass_yes_no`; most rows also carry `top_ids` and `top_lp` (the frozen model's top-20 first-token log-probabilities, used by `C3`).

**Outputs** (`outputs/s1/runs/<run>/`):

- `eval_*_logit.jsonl`: `rid`, `probs` (probabilities of `cands`, renormalized over the candidates; `probs[0]` is P(Yes)), `mass` (probability mass of the candidates before renormalization).
- `eval_*_gen.jsonl`: `rid`, `text` (generated output), `pred` (parsed final answer; `null` if none), `explicit` (whether an `Answer:` line was found).
- `eval_e3force.jsonl`: one record per grid item and condition (`cond`: `img`, `hidden`, `conflict`, `selfimg`, `selfhidden`), with `grid_rid`, `p_yes`, `mass`, `facts_answer` (the answer implied by the facts in the assistant prefix) and the item fields `n`, `predicate`, `pattern`, `rot`, `group`, `vals`, `answer`.
- `train_meta.json`: design, item file, seed, model, number of items and steps, and LoRA hyperparameters. Item-file and teacher paths in it are relative to the repository root (see [Training items](#training-items)); runs whose file lacks `items` used the default `data/s1/train_items.jsonl`.
- `train_log.jsonl`: `step`, `lr`, `grad_norm`, `ce` (training loss), `min` (elapsed minutes).
- `eval_e3_done`: empty marker written when a run's grid evaluation completed.

## Image paths

Image paths (in `segments` of evaluation items and in `paths` of training items) are relative to an images root with this layout:

```
<images root>/
  clevr/train/CLEVR_train_XXXXXX.png   CLEVR v1.0, CLEVR_v1.0/images/train/   (8,774 files, training only)
  clevr/val/CLEVR_val_XXXXXX.png       CLEVR v1.0, CLEVR_v1.0/images/val/     (3,377 files)
  coco/train2017/XXXXXXXXXXXX.jpg      COCO 2017 train images                 (11,239 files)
  coco/val2017/XXXXXXXXXXXX.jpg        COCO 2017 val images                   (209 files)
```

Each path names the file's location in the original dataset, and the original files are used unmodified. Visual Haystacks items reference COCO 2017 images, so their paths point to `coco/train2017/` or `coco/val2017/`. No other field was changed.

The analysis scripts never open images: they read only the item fields and the model outputs. Images are needed only to re-run model evaluation (`scripts/s1_eval.py`) or training (`scripts/s1_train.py`), or to draw image thumbnails in figures.

## Restoring the layout

From the repository root:

```bash
python data_release/restore.py
```

This decompresses every file to `data/...` and `outputs/s1/runs/...` and copies the other files; existing files are kept unless `--force` is given. Equivalently, decompress each `.jsonl.gz` with `gunzip -k` and copy the result, together with the `.json` and `eval_e3_done` files, to the same relative path under the repository root.

To re-run training or model evaluation (off-the-shelf models directly; trained designs after retraining with `scripts/s1_train.py`), place the images under one root, for example `data/images/` (`data/images/clevr/train/`, `data/images/clevr/val/`, `data/images/coco/train2017/`, `data/images/coco/val2017/`; symbolic links to existing copies work), and let the restore step prefix the image paths of the evaluation and training items:

```bash
python data_release/restore.py --images-root data/images
```

The prefixed paths resolve when commands are run from the repository root; an absolute images root works from anywhere.

## Re-running the analyses

After restoring, run the scripts from the repository root as listed in the main README (*Paper results map*), for example:

```bash
python scripts/p1_analyze.py      # writes outputs/p1/p1.json, p1.md
python scripts/p7_analyze.py      # writes outputs/p7/p7.json, p7.md
```

One further analysis is included in `scripts/`: `p7_analyze.py` (count versus coverage in all three families with three seeds). The analyses need `numpy`; `p5b_posthoc.py` also needs `scipy`.

`scripts/e3_analyze.py` pools every run directory it finds under `outputs/s1/runs/`. The paper's results from this script use seeds 1 and 2 of the 11 designs listed in `E3_RUNS` in `restore.py`, plus `base`; with the full release, the seed-3 runs `A_s3` and `A23_s3` would also enter the `A` and `A23` arms. To reproduce those results, restore with `--e3-view`, which copies the grid outputs of exactly those runs to `outputs/s1/runs_e3/`, and point the script there:

```bash
python data_release/restore.py --e3-view
E3_RUNS=outputs/s1/runs_e3 python scripts/e3_analyze.py
# PowerShell: $env:E3_RUNS = "outputs/s1/runs_e3"; python scripts/e3_analyze.py
```

The probe analysis `scripts/p3_analyze.py` cannot be re-run from this release: it reads per-layer hidden states and attention at the answer position (`outputs/p3/<run>.npz`, about 113 MB per checkpoint), which exceed GitHub's file size limit. They are produced by `scripts/p3_extract.py` from the trained checkpoints.

## Checking position coverage

`scripts/p1_build.py` builds the edge-decisive, 2+4-img and 1/8 training sets from the 2+3-img items (`data/e3/train_23.jsonl`) and the two-image items (`data/s1/train_items.jsonl`). It asserts that every three-image answer of the edge-decisive set is determined by the first and last images (the middle slot is not covered), that the same does not hold for the three-image items of 2+3-img, that each set has 11,600 unique items with answers that follow from their facts, and that no training image occurs in the evaluation grid or among the held-out images (`data/sealed_image_ids.json`). After restoring:

```bash
python scripts/p1_build.py
```

The script overwrites `data/p1/train_3edge.jsonl`, `train_24.jsonl`, `train_23q.jsonl` and `build_report.json`; the rebuilt item files have the SHA-256 listed in `MANIFEST.tsv` (on Windows, after converting line endings to LF). Under the coverage definition of the main README (two items whose facts differ only at that slot and whose answers differ, for the same predicate), the released three-image items of 2+3-img and 2+3 (1/8) cover slots 1 to 3, the edge-decisive items cover slots 1 and 3, and the four-image items of 2+4-img cover slots 1 to 4, in each image source.

## Image sources and licenses

No image is distributed here. The item files contain file names, prompts, and labels derived from the annotations below.

- **CLEVR v1.0** (Johnson et al., CVPR 2017): images and scene annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Download: <https://cs.stanford.edu/people/jcjohns/clevr/>.
- **COCO 2017** (Lin et al., ECCV 2014): annotations under CC BY 4.0; the images remain under the [Flickr Terms of Use](https://www.flickr.com/help/terms) of their owners. Terms: <https://cocodataset.org/#termsofuse>. Download: <https://cocodataset.org/#download> (2017 train and val images).
- **Visual Haystacks** (Wu et al., ICLR 2025): questions under the MIT License, <https://huggingface.co/datasets/tsunghanwu/visual_haystacks>; project page <https://visual-haystacks.github.io>, code <https://github.com/visual-haystacks/vhs_benchmark>. The images are COCO 2017 images and follow the COCO terms. The released items use the single-needle `VHs_large` split with five images per question, without questions whose images occur in any training set of this study.

The item files and model outputs in this folder are released under the repository's MIT License, subject to the licenses of the datasets they are derived from.
