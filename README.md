# EPIC challenge: InitiationNet ensembles for csRNA-seq initiation prediction

Code for team **horse-pusher**'s submissions to the [EPIC challenge](https://epic.autosome.org) (sequence-based prediction of Pol II transcription initiation in five non-model species: moth *Plodia interpunctella*, milkweed bug *Oncopeltus fasciatus*, oyster *Crassostrea gigas*, octopus, spiny dogfish; *Nematostella* as the toy species).

**No challenge data are included** (the data usage agreement forbids redistributing them), and no model weights are stored in this repository (see "Model weights").

## What it does
A sequence-only convolutional network ("InitiationNet": a base-resolution local branch plus a four-level strided, dilated residual tower, reverse-complement weight sharing) predicts the log-rate of csRNA-seq 5'-end read starts at every base and strand. It is trained with a negative-binomial loss on 8,192-bp windows, one set of models per species, then retrained on all contigs. Ensembles of 6-23 models are averaged in log-rate space, broken outputs are ignored locally, and scores are mapped to the 5-decimal submission format as rank^-0.7. The architecture follows the organizers' public AI-agent baseline (`epic_solution`), which we extended (loss, wider/larger variants, extra blocks, ensembling, post-processing). No pretrained genomic models are used in any submitted file.

Board results at the end of the challenge (AUPRC / Spearman, best file per species, 2026-12-17): moth .288 / .592, milkweed bug .265 / .540, oyster .184 / .417, octopus .118 / .440, dogfish .240 / .567.
Details, what worked and what did not: [docs/LESSONS_AND_NOTES.md](docs/LESSONS_AND_NOTES.md) and [docs/FINDINGS_2026-12-18.md](docs/FINDINGS_2026-12-18.md).

## Layout
| path | contents |
|---|---|
| `code/model.py` | InitiationNet and losses (negative binomial, options for auxiliary heads, multi-kernel stem, LSTM) |
| `code/train2.py`, `train.py` | trainer (`--nb`, `--init-from`, `--length`, `--hardneg`, `--aux-*`, `--stem-k`), window sampler |
| `code/predict.py`, `eval_stream.py` | tiled genome prediction; streaming held-out evaluator (AUPRC, Spearman, alpha rule) |
| `code/make_submission2.py` | ensemble mean of log-rates, `--ood-thresh/--ood-dilate` broken-output suppression, rank^-alpha levels, submission file |
| `code/scan.py` | **stand-alone sequence scanner**: any FASTA + model files -> scores (see below) |
| `code/prep_genome.py`, `epicdata.py`, `pick_holdout.py` | data preparation (template indices, sparse targets), held-out contig selection |
| `tools/` | diagnostics and experiments (per-contig AUPRC, aggregator/post-processing/TTA tests, hard-negative mining, TF-MoDISCo window extraction and attributions) |
| `scripts/` | build scripts: `final_species.sh` (held-out build), `final_full.sh` (all-contig build), evaluation wrappers |
| `infra/` | the rental/queue tooling we used (reference only, site-specific; configure `DATA_HOST`, `REPO_DIR`) |
| `docs/` | working notes, findings, literature and rules notes |

## Install
```
conda env create -f environment.yml     # or: pip install -r requirements.txt
```
Python 3.11, PyTorch >= 2.5 (CUDA optional; the scanner also runs on CPU), NumPy, pandas, SciPy, scikit-learn, pyarrow.

## Score any sequence (stand-alone scanner)
```
python code/scan.py --fasta genome.fa.gz --models run1/ckpt.pt run2/ckpt.pt ... --out scores --levels
```
Writes `scores.npz` (per contig and strand, the ensemble log-rate per base), and with `--levels` the submission-style file (`scores.levels.txt.gz`: plus strand of every contig in FASTA order, then the minus strand; rank^-0.7 levels, N = 0). It needs only PyTorch, NumPy and `model.py`; no challenge data. Reverse-complementing the input swaps the two strands exactly when a contig fits in one window; with window tiling the two orientations differ slightly because the strided tower is not shift-invariant.

## Reproduce a species file
Expected working layout (run from the work directory; paths can be changed with `EPIC_PREP`, `EPIC_SPARSE`):
```
epic/prep/<assembly>/...      # from code/prep_genome.py (sequence array, contig table, whitelist index)
epic/sparse/<assembly>.cs_train.tsv.gz   # sparse csRNA targets (template index, count)
epic/runs/holdouts.json       # held-out contigs from code/pick_holdout.py
```
1. Train members, e.g. `python code/train2.py --asm <assembly> --steps 192000 --seed 0 --nb --seqhead --rezero --drop 0.1 --droppath 0.1 --head-blocks 1 --out epic/runs/<name>` (recipes: compact = defaults above; wide = `--ch-local 96 --tower 128 192 256 320`; xl = `--ch-local 128 --tower 160 256 384 512 --depth 3`). Add `--val-contigs <contigs>` for held-out experiments; omit it to train on all contigs.
2. Build and validate a submission: `bash scripts/final_full.sh <assembly> <tag> <run1> <run2> ...` (set `MS_EXTRA="--ood-thresh 12 --ood-dilate 1000"` for the broken-output suppression).

## Model weights
Weights are not committed to GitHub (2.6 GB in total). The final ensembles (59 checkpoints) are hosted on Hugging Face: https://huggingface.co/vikmonster1/epic-initiationnet-models, one folder per species with a `MANIFEST.txt` listing the member checkpoints (each file is one ensemble member and loads directly into `code/scan.py`).
```
pip install huggingface_hub
hf download vikmonster1/epic-initiationnet-models --local-dir weights
python code/scan.py --fasta genome.fa.gz --models weights/moth_ilPloInte3.2/*.pt --out scores --levels
```

## Data policy and third-party material
- Training used only the challenge data. No external annotation, RNA-seq, conservation tracks or pretrained genomic models went into any submitted file.
- Architecture adapted from the organizers' public baseline (`epic_solution`, EPIC AI-solution write-up). The human ProCapNet (`multimolecule/procapnet`) was used only in side experiments (`code/procapnet.py`, `code/finetune_procap.py`); TF-MoDISCo (modisco-lite) and the JASPAR 2024 catalog only for motif analysis (`tools/`).
- Code was developed with an AI coding assistant (Claude, via Claude Code); see the challenge write-up.

## License
MIT (see `LICENSE`). The architecture is adapted from the organizers' public baseline; see "Data policy and third-party material".
