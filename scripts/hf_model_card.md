---
license: mit
tags: [genomics, transcription-initiation, csRNA-seq, EPIC-challenge, pytorch]
---
# EPIC challenge: InitiationNet model ensembles (team horse-pusher)

Trained model checkpoints behind the five submitted prediction files of the EPIC challenge (sequence-based prediction of Pol II initiation, csRNA-seq 5' read starts). One folder per species; each `*.pt` is one ensemble member (a PyTorch checkpoint with the model arguments and weights) and `MANIFEST.txt` lists the members and sizes.

- Code, training recipes and the stand-alone scanner: https://github.com/vikmonster/epic-initiationnet-submission
- Use: `python code/scan.py --fasta genome.fa.gz --models <folder>/*.pt --out scores --levels`
- Models are 2.6 M to 36 M parameters; ensembles per species: moth 6, milkweed bug 6, oyster 13, octopus 11, dogfish 23 members. Scores are averaged in log-rate space with local suppression of broken outputs, then mapped to levels as rank^-0.7.
- Trained only on the provided EPIC challenge data from random initialisation (no pretrained weights). The training data are not redistributed.
- License: MIT.

## Contents
| folder | ensemble members | submitted file | board AUPRC / Spearman (2026-12-17) |
|---|---|---|---|
| `moth_ilPloInte3.2` | 6 compact models (all contigs) | `ilPloInte3.2_full6_ood` | .288 / .592 |
| `milkweed_bug_Ofas_2.0` | 4 wide + 2 large (all contigs) | `Ofas_2.0_full6` | .265 / .540 |
| `oyster_cgigas_uk_roslin_v1` | 8 wide + 5 large (all contigs) | `cgigas_uk_roslin_v1_all13_ood` | .184 / .417 |
| `octopus_ASM119413v2` | 11 models (held-out-trained) | `ASM119413v2_v7_x11` | .118 / .440 |
| `dogfish_sSquSuc5.hap2` | 23 models (9 all-contig, 4 fine-tuned on 64 kb windows, 10 held-out-trained) | `sSquSuc5.hap2_all27_ood` | .240 / .567 |

Scores are combined by the mean of the members' log-rates with local suppression of broken outputs (`--ood-thresh 12 --ood-dilate 1000` in `scan.py`, the default).
