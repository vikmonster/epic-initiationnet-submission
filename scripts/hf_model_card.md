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
