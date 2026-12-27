# EPIC challenge (team "horse-pusher"): what worked, what paid off, what we learned

Working notes for the write-up (written 2026-12-28). Numbers are board scores (AUPRC / Spearman) from the leaderboard rows, held-out numbers are from our own held-out train contigs. LOG.md is the full chronological record (350+ entries); FINDINGS_2026-12-18.md is the short consolidated findings; LITERATURE.md has the rules and public-posts check. The board table below is the 2026-12-17 state.

---------------------------------------------------------------------------------------------------

## 0. One-page summary

**Task.** Predict Pol II initiation (csRNA-seq 5' read-start counts, ~2.6e-4 of positions positive, heavy-tailed counts) from genome sequence alone for five non-model species (moth, milkweed bug, oyster, octopus, spiny dogfish; Nematostella as a toy). Metrics: AUPRC over all positions, Spearman over positive positions. Submission: one value per template position, 5-decimal levels.

**What we built.** A reverse-complement-equivariant dilated residual CNN ("InitiationNet": local branch + 4-level strided tower, 2.5-19 M parameters), trained with a negative-binomial loss on 8 kb windows, ensembles of 6-23 models per species, trained on ALL contigs for the final files, scores averaged in log-rate space with broken-output suppression, mapped to levels with rank^-0.7.

**What paid off most (board effect):**
1. Out-of-distribution (OOD) suppression before averaging: dogfish AUPRC .132 -> .222 (+68%), Spearman +.20, with no retraining.
2. Retraining the chosen recipe on all contigs: bug +11%, oyster +7%, dogfish +10.6%, moth +3%.
3. Negative-binomial loss instead of Poisson: +10-45% AUPRC (held-out, all species).
4. Ensembling many diverse members (strongly diminishing returns after ~10-20).
5. Training length on large genomes, and wider/xl models for bigger genomes.
6. Output mapping rank^-alpha with the dense-rank scorer in mind (+44-55% Spearman for ~0.5% AUPRC in the organizers' own write-up; we adopted it and tuned alpha).

**What did not pay off (each tested with a paired or multi-seed design):** pooled multi-species training, human ProCapNet (zero-shot and fine-tuned), hard negatives (except dogfish held-out), long windows, LSTM layers, extra loss terms, six auxiliary-head variants, ensemble post-processing, shift-averaging, alternative ensemble aggregators, bigger models on moth, multi-kernel first layer. See section 5.

**The biggest lessons:** (a) look at the raw prediction tails of every model on the real test set before trusting any held-out number; (b) held-out calibration is species-specific, so judge by the board for dogfish; (c) seed variance is huge on big genomes, so pair experiments or use many seeds; (d) most of our "wins" were infrastructure/inference-side (suppressing spikes, full-data retraining), not new modelling ideas; (e) verify every rented box, deploy, and queued job within minutes, because most of our lost time and money came from unverified steps.

---------------------------------------------------------------------------------------------------

## 1. Score history (board, AUPRC / Spearman)

| species | first uploads | mid (Nov 24-Dec 2) | best before full-data | final-phase best (12-17) | top team (last seen) |
|---|---|---|---|---|---|
| moth | .26436 / .53087 (v0, rank 21), .27333 / .57072 (v3, rank 11) | .27673 / .57461 | - | **.28758 / .5919** (6 full-data combo2nb) | .34071 / .63277 (AI4Sci) |
| bug (milkweed) | .21642 / .48081 | .23517 / .4984 | .23877 / .50238 | **.26514 / .5398** (6 full-data, 4 wide + 2 xl) | ~.31 / .56 |
| oyster | .15367 / .36778 | .16619 / .38031 | .17778 / .41621 (full6) | **.18371 / .41721** (8 wide + 5 xl, full-data) | ~.23 / .45 |
| octopus | .1081 / .43735 | - | .11785 / .44 (v7_x11) | **.11785 / .44** (full-data variants .1155-.1159 / .440-.449) | ~.14 / .51 |
| dogfish | .10925 / .39464, .11935 / .38702 | .11742 / .35337, .11899 / .34237 | .13195 / .35841 (full4) | **.24008 / .56736** (23 members, OOD-suppressed) | .343 / .635 (AI4Sci); 8th ~.26 / .56 |

Dogfish trajectory in the order uploaded: .109 -> .119 -> .117 -> .119 -> .132 (full-data) -> .222 (OOD suppression) -> .238 (18 members) -> .240 (23 members). Every dogfish number before the OOD fix was held down by the same hidden defect.

Ranks on the board for all submissions sit in the ~170-250 range per species; the top-10 are about 15-20% ahead on AUPRC (moth, dogfish, bug) and ~25% ahead on octopus Spearman.

---------------------------------------------------------------------------------------------------

## 2. Methodology (draft text for the write-up)

### 2.1 Data and preprocessing
- Provided: genome FASTA with soft-masking, per-species train/test whitelists (positions to be scored), template files (one score per template position, both strands), csRNA replicate tracks (pooled dense file per species + per-replicate bed/txt, filtered and unfiltered), the matched sRNA-seq control library (files named rnaseq-*; train contigs only; the organizers' page calls it a background control, not scored). Earlier notes of ours called these files 'RNA-seq': that was a mislabel.
- We converted the genome to a uint8 sequence array (0-3 upper ACGT, 4-7 lowercase, 8 = N), built the template-index <-> genome-coordinate mapping (plus block then minus block, whitelist intervals in file order) and stored the csRNA targets as sparse (template index, count) lists. A global position index cache per assembly is built once.
- Validation contigs: a small set of the largest train contigs per species ("tune" contigs choose alpha, "report" contigs score), never used in training for the held-out experiments. Final models are trained on all contigs.
- N positions are forced to the minimum level (they are near-certain negatives, >10^4-fold depleted).

### 2.2 Model (InitiationNet)
- Input: 6 channels (ACGT one-hot, lowercase flag, N flag). Output: one log-rate per base for the + strand; the - strand is the same network applied to the reverse complement (RC equivariance by construction, also used as augmentation and at inference).
- Stem conv (k=11) + local residual blocks at base resolution; a 4-level strided tower (stride 4 per level, dilated residual blocks) whose levels are upsampled and added to the local features; a 1x1 fusion head.
- Recipes: base (ch-local 64, tower 96..192, 2.5 M); wide (ch-local 96, tower 128..320, 6 M); xl (ch-local 128, tower 160..512, depth 3, 18.8 M); "combo2nb" extras = raw-sequence/stem pass-through into the head, ReZero gates on the tower contributions, channel dropout .1, stochastic depth .1, one extra head block. Moth uses combo2nb (small); the larger genomes use wide/xl and combo2nb-wide.
- Options we implemented and tested but did not keep: LSTM/GRU layers, multi-kernel stem, auxiliary heads (window BCE, per-replicate, coarse counts, RNA-seq), per-position dispersion, mutation augmentation, hard-negative sampling, long windows.

### 2.3 Loss and training
- Negative-binomial NLL with one learnable global dispersion (variance = mu + phi mu^2); masked to whitelisted positions; both strands averaged.
- Windows of 8,192 bp, 50% centred on a positive, 50% uniform; random contig positions; reverse-complement handled by the model; batch 8; AdamW, one-cycle LR (peak 2e-3), weight decay 1e-2, bf16 where supported; gradient clipping 1.0; 96k steps (small genomes screening), 192k (moth, oyster), 288-384k (bug, octopus, dogfish).
- Seeds: each member differs by seed, recipe (base/wide/xl/combo2nb) and length.

### 2.4 Inference and ensembling
- Whole-genome prediction by tiling 8,192-bp windows with 512-bp crops (stride 7,168); plus and minus strands from forward passes on the sequence and its reverse complement.
- Ensemble = mean of member log-rates (we tested median/trimmed/clipped/rank/rate means: no better).
- **OOD suppression (important):** any member log-rate above 12 (real sites on held-out contigs never exceed ~11) marks a broken output; that member is ignored within +-1,000 positions and the remaining members fill in. Needed for dogfish, irrelevant for the other species (0-4 positions).
- Levels: rank over all non-N positions, level = rank^-alpha (alpha .7, capped because the board prefers lower alpha than held-out), 5 decimals, N -> 0. Alpha was chosen per ensemble on tune contigs with max(ln AUPRC + ln Spearman) before the full-data phase; full-data files use the fixed alpha .7.

### 2.5 Compute
Laptop (RTX A500) for orchestration; lab machines: the data host (GTX 1080), an Apple M4 machine (M4, MPS, training only), a shared RTX 3060 desktop (RTX 3060, shared with another project); rented on-demand vast.ai GPUs (RTX 4070-class, $0.12-0.22/h, two jobs per box). Total rented spend over the whole challenge: roughly $35-45 (no exact ledger; about $11 for the full-data wave including a $5 mistake, ~$3 dogfish members, ~$5 octopus/oyster wave, ~$6-7 in the first rentals, remainder small experiment boxes).

### 2.6 Use of pretrained models (for the disclosure)
Final submissions contain NO pretrained weights. We used the human ProCapNet (HuggingFace multimolecule/procapnet port; checkpoint date to be filled in from the model card) only in experiments (zero-shot scoring on all five species and fine-tuning on dogfish/octopus/milkweed); it did not enter any submitted file. All training data are the provided challenge data. Tools: AI-assisted workflow (Claude) for code, orchestration and analysis; state this if the write-up asks for tooling disclosure.

---------------------------------------------------------------------------------------------------

## 3. What worked, in detail (with how strongly we know it)

**3.1 OOD suppression before averaging (strongest single effect; strong evidence).**
Diagnosis path worth telling in the write-up: the full-data dogfish file with long windows scored .067, half of the 8k version. Per-contig checks and cross-model correlations showed the models were sane (64k preds correlated .895 with their 8k parents), so the board drop looked unexplained. Looking at the top of the raw test predictions showed some members emitting log-rates of 100-2,200 in 3-6 kb repeat-rich stretches of the two unseen test chromosomes (the model head is unbounded and the NB training clamp hides this). The mean of log-rates puts those stretches at the very top of the ranking, so the highest-ranked ~50,000 positions of every dogfish file we had ever built were junk. Ignoring broken members locally: dogfish .132 -> .222 AUPRC and .358 -> .562 Spearman with the same four models. Why held-out did not show it: the held-out contigs never produced such stretches. Evidence it is real: a +68% board jump from a change that only removes positions above a threshold no real site reaches.
Lesson: always inspect score tails per model on the real test input; a bounded output or a robust aggregator should have been in the design from day one.

**3.2 Retraining the recipe on all contigs (strong evidence, board-confirmed on 4 of 5 species).**
For each species we held out 8-19% of training contigs for validation in the recipe phase and never used them again. Retraining the same recipes without any held-out set: bug +11%, oyster +7%, dogfish +10.6%, moth +3%, octopus -1.6% (octopus: noise). Lesson: use held-out only to choose recipes, then retrain; this is cheap and nearly always positive for genomes where the validation set was a big fraction.

**3.3 Negative-binomial loss (strong evidence, held-out multi-seed).** Counts are heavy tailed (46% of positives have count 1, a few exceed 10^5); Poisson under-disperses and lets single huge counts dominate. NB with a global dispersion: +10% (Nematostella), +16% (moth), +17-20% (milkweed), +24-40% (dogfish), +32% (oyster) AUPRC, and it was the main source of Spearman gains.

**3.4 Ensembling (strong, saturating).** Moth held-out single .224 -> 10 members .290; dogfish board 4 -> 8 -> 18 -> 23 members: .222 -> .230 -> .238 -> .240; moth 4 -> 6 full-data seeds +0.9%. Diversity (wide + xl, different lengths) helped more than more seeds of one recipe (oyster mix of wide and xl +1.6% over xl alone). Mixing held-out-trained and full-data members helped dogfish (+7%) but not moth (-1%).

**3.5 Output mapping and the scorer (strong; adopted from our own analysis and confirmed by the organizers' write-up).** The scorer's Spearman is on positives only and uses dense ranks of the submitted levels, so coarse top levels help (+.2 Spearman vs fine levels); AUPRC needs fine ranking at the top; rank^-alpha spends the 100k levels sensibly. Alpha above .7 overshoots on the board (penalty ~3x held-out).

**3.6 Length and width on big genomes (strong).** Wide 288k vs 96k: +21-24% on octopus/dogfish; moth/oyster saturate near 192k; width gives nothing on moth, +5-11% on larger genomes at 96k.

**3.7 The infrastructure itself paid off.** Value-ranked on-demand rentals at ~$0.12-0.2/h, two jobs per box, per-file resumable data copy, cost watchers, and a script that builds and validates a species file unattended. That made 20+ full-data models per species affordable in days.

---------------------------------------------------------------------------------------------------

## 4. Biology and data observations (good material for the write-up)

- **Initiator grammar is shared.** Initiator dinucleotide / base log-odds correlate r .82-.95 across species; 6-mer context clusters oyster/octopus/dogfish (r .73-.78) with the two insects as outliers. TF-MoDISCo on our own models found ordinary promoter motifs in every species: ETS/GABPA-like (ACTTCCG; dogfish, oyster), YY1/YY2 (dogfish, milkweed), NF-Y/CCAAT (oyster), GATA (dogfish), homeobox/MEIS (moth), DRE/Dref (milkweed), AT-rich/TATA-like and forkhead signals (octopus, oyster, moth). Nothing species-specific explains the weak species. Despite this similarity, pooled training lost 9-37% (the species-specific context matters more than shared grammar).
- **Repeats.** Initiation sites are strongly depleted in soft-masked sequence (fractions at repeat bases: dogfish .11 vs genome .58; oyster .09; milkweed .14; moth .21; octopus .23), but the model still emits wild outputs on unseen repeat-rich stretches (see 3.1).
- **sRNA-seq control 5' ends (files named rnaseq-*) coincide with csRNA sites** (moth: 46% of RNA-seq start sites have a csRNA site within 3 bp vs 3% for a shifted control; 58% within 10 bp), as expected for a background library of short RNAs; using it as an auxiliary training target did not help.
- **Dogfish test set = two whole unseen chromosomes** (101 Mb, 64 Mb) plus 13 small scaffolds; large chromosomes dominate the training/validation positives, so held-out AUPRC (dominated by a 249 Mb chromosome) overestimated the board by ~1.5x; per-contig AUPRC on a 59 Mb chromosome (.113 for the ensemble) matched the board ratio.
- **Replicates are separate files** (r1/r2, plus "unfiltered" tracks); we trained on the pooled dense track and never found a use for the per-replicate structure.
- **N bases** are almost never initiation sites; **GC content** is the strongest confounder in the organizers' preprint (we did not exploit contig-level composition).

---------------------------------------------------------------------------------------------------

## 5. What did not work (tested, with design and verdict)

| idea | test | result |
|---|---|---|
| Pooled multi-species trunk | oyster+octopus+dogfish (similar group) and moth+oyster+milkweed, wide, NB | 9-52% worse than single-species |
| Cross-species fine-tuning / zero-shot | init from another species; zero-shot | gain was only the learning rate; zero-shot AUPRC ~0.01 |
| Human ProCapNet (zero-shot and fine-tuned, 12k steps) | dogfish, octopus, milkweed held-out slices | count ordering transfers to large genomes (dogfish 94% of our Spearman), AUPRC 4-10x worse; averaging hurts AUPRC |
| Hard negatives (mine model false positives) | paired fine-tune, 2 seeds | dogfish +5-6% held-out; oyster 0%, milkweed +1%; no gain on the proxy contig |
| Long windows 32k/64k | paired fine-tune, 3 runs | dogfish held-out +15-20% (single big chromosome), milkweed +2.5%, oyster +3.6%, 59 Mb chromosome -7%; 64k full-data file .067 on the board (spikes) |
| LSTM/GRU on coarse tower levels | moth 96k | identical |
| Extra loss terms | presence BCE, multinomial profile | BCE null; multinomial AUPRC -20% (Spearman +.015) |
| Auxiliary heads (6 variants) | oyster 96k from scratch, 2-4 seeds; moth 2 seeds | per-replicate -1.8%; coarse counts -28%; all heads -8%; sRNA-control head (our '--aux-rnaseq', files rnaseq-*) null; 65-bp window BCE +2.9% oyster / +2.5% moth AUPRC but Spearman -.007..-.013: net zero |
| Bigger models | moth xl, octopus combo2nb, oyster xl only | moth xl -2.8%; octopus combo2nb -10%; oyster xl alone -1.6% vs mixed |
| Ensemble aggregators | moth 21 members: median, trimmed, clipped, rank, rate mean, max, mean +- std | none beats mean log-rate on AUPRC (+-0.3%); some raise Spearman at a larger AUPRC cost |
| Neighbour post-processing | suppression, peak boost, contrast on moth held-out | all worse |
| Shift-averaging TTA | moth single model, 4 tiling phases | +0.9% AUPRC at 4x cost: not adopted |
| Multi-kernel first layer (IBIS tip) | moth 96k, 3 seeds | -0.4% (null); single kernel 25: -4.4% |
| Window stitching, masking suspect positions, mutation augmentation, per-position dispersion head, EMA, stronger regularisation, width on moth | earlier held-out screens | null or negative |
| Catalog motif (JASPAR) input features | not run: MoDISCo showed our models already learn these | skipped |

Pattern: most refinements to the single-model recipe were null at the +-3% level, which is also about our noise floor.

---------------------------------------------------------------------------------------------------

## 6. Evaluation lessons

1. **Held-out is species-specific.** Board/held-out ratios: moth AUPRC x0.90; bug x0.98; oyster x1.04; octopus x1.02 (but octopus held-out Spearman .33 vs board .44); dogfish x0.64-0.86 (and held-out file ranking was unreliable). Calibrate every species separately before trusting a ranking of recipes.
2. **Seed variance is large on big genomes.** Dogfish single models ranged .075-.175 AUPRC for the same recipe; a "lucky seed" inflated held-out and board numbers. Selecting the best seed on held-out is optimistic; ensembles of equal-recipe seeds are more honest.
3. **Paired designs beat from-scratch comparisons** when seed noise is large: same init + same seed, fine-tuning arms differing by one option, controls with two seeds (controls agreed within 1%).
4. **A stream-evaluator quirk**: the moth Spearman from our fast evaluator reads ~.43-.44 where the official-style numbers are ~.52-.59 (level-count glitch, 440-530 levels instead of ~1,500); AUPRC is unaffected. Compare within one evaluator only.
5. **Check the real test inputs.** The two worst surprises (dogfish spikes, long-window collapse) came from the test chromosomes behaving differently from held-out ones.
6. **Per-contig diagnostics are cheap and decisive** (analyze_contigs.py, saved ensemble arrays for offline post-processing tests).
7. Board uploads are scarce evidence (10/day, last submission may count): use them for decisions that held-out cannot make (full-data vs held-out recipes, dogfish).

---------------------------------------------------------------------------------------------------

## 7. Process and engineering lessons (honest list)

What cost us time or money, and the fix:
- **Unverified rentals.** A $5, 42-hour idle octopus box (data copy hit connection errors, a truncated label file and a missing "data ready" marker made every job crash or never start). Fix: verify DATA_OK, queue START lines and the first training line of EVERY job within 10 minutes; the data-copy script now checks the gzip and retries the marker.
- **Watchers died silently** when the laptop-side session restarted (and /tmp was wiped): finished models were not collected and idle boxes not destroyed. Fix: check for watcher processes at every check-in; keep scripts in the repo, not /tmp.
- **Rentals depended on the lab LAN** (data source = the data host). When the home network dropped, a box was rented with no data. Fix: check reachability first (rental wrapper does).
- **Deploy mistakes**: a redirect on a multi-file ssh deploy blanked two scripts on the data host for two minutes; a deploy without its stdin file hung; model code was not deployed before evaluating checkpoints that needed it (evals silently did nothing for an hour). Fix: deploy with an explicit stdin file, verify sizes, check that the first eval writes a result line.
- **Two jobs loading the same genome at once**: OOM kill (exit 137) on a 30 GB box; cache-file race on a new genome (EOFError "No data left in file"). Fix: stagger the second runner's start; rerun single jobs alone.
- **Disk filled** on the data host with prediction caches (590 GB, per-model test predictions are 0.8-1.7 GB each); we deleted caches per species after finishing. Check df before builds; verify cached file sizes.
- **Process hygiene**: `pkill -f` with a pattern that appears in your own command line kills your shell; kill by PID. Commands sent to a shared RTX 3060 desktop lose shell variables (double expansion): send scripts via stdin.
- **Held-out misled us on dogfish** for weeks; we over-trusted single held-out numbers until the board contradicted them.
- **Documentation lag**: FINDINGS.md stayed on the Nov 24 snapshot while LOG.md was current; the consolidated file fixes this, but keep one source updated as you go.
- **Cost control**: on-demand boxes with a cap and auto-destroy are cheap (~$0.12-0.22/h); the rental script now ranks by deep-learning performance per dollar and caps price; a 3060 is ~3x slower than a 4080-class card at about 0.4x the hourly price, so no per-model saving.

---------------------------------------------------------------------------------------------------

## 8. How the work was organised (useful for the write-up timeline)

- Nov 15-19: data download/validation, sparse targets, base InitiationNet, Poisson baselines on all five species, official-scorer validation; first moth upload (rank 21).
- Nov 19-24: architecture arms on Nematostella and moth (combo family), NB loss discovery, alpha rule, ensembles; vast.ai rentals; moth reached rank 11.
- Nov 24-Dec 3: longer training, wide/xl for big genomes, pretrained ProCapNet experiments, cross-species and pooling negatives, calibration against the board.
- Dec 3-14: full-data retraining wave, the dogfish OOD discovery (+68%), ensemble growth, octopus/oyster waves.
- Dec 15-22: auxiliary-head, loss, post-processing, aggregation, TTA and stem experiments (all null or marginal); literature and public-posts check; consolidated notes.

---------------------------------------------------------------------------------------------------

## 9. If we started over (playbook)

1. Day 1-3: build the data pipeline and the scorer-faithful evaluator; **a held-out evaluator that also reports per-contig AUPRC and the top-tail of the raw predictions per model**; verify the board calibration per species with one upload each.
2. Use the NB loss, a bounded or softly clamped output (or OOD suppression from the start), and the rank^-alpha mapping.
3. Pick recipes by paired comparisons on one cheap species (moth, oyster), then retrain on all contigs for the final models; budget most compute for many diverse members of the one or two best recipes.
4. Treat large, repeat-rich genomes as a separate problem: inspect test-chromosome prediction tails, expect seed instability, and ensemble more.
5. Keep infrastructure scripts in the repo with verification steps (data, queue, first training line), cost caps and process checks; never rely on /tmp.
6. Spend the remaining time on diversity (different families, input scales, perhaps a pretrained-feature member) rather than refining one recipe, because single-recipe refinements all landed within noise.

---------------------------------------------------------------------------------------------------

## 10. What we did not try (honest gaps; candidates for the write-up's "future work")

- Distilling the ensemble into a single student (best-evidenced technique in the training-tricks literature, on STARR-seq regression; not verified on sparse counts); self-training on the test chromosomes' unlabeled sequence is a rules gray area.
- Soft-clamped outputs + EMA/SWA to remove spike-prone behaviour at the source.
- Fold (chromosome-held-out) ensembles with early stopping (as CLIPNET/ProCapNet do), instead of all seeds on all contigs.
- A fine-tuned Nucleotide Transformer v3 or AlphaGenome/Evo2 features as an ensemble member (one public team uses NTv3; IBIS saw DNA LMs lose to supervised CNNs).
- A different CNN family (e.g. ConvNeXt/SE-block) rather than small tweaks to ours; transformer layers on the coarse levels.
- Per-species alpha tuning on full-data files; weighting ensemble members by validation quality.
- Understanding why the leaders (AI4Sci: .341 moth, .343 dogfish) are 15-20% ahead: nothing public explains it.

---------------------------------------------------------------------------------------------------

## 11. Where things are (repo map)

- Model/trainer: solution_code/code/model.py, train2.py (options: --nb, --aux-*, --hardneg, --stem-k, --init-from, --length), train.py (windows/sampler), epicdata.py (index mapping), predict.py (tiling inference, --shift), make_submission2.py (log-rate mean, --ood-thresh/--ood-dilate, --clip, rank^-alpha, validation hooks), eval_stream.py (streaming held-out evaluator), analyze_contigs.py, agg_test.py, postproc_test.py, tta_test.py, extract_windows.py + attribute.py (TF-MoDISCo pipeline), procapnet.py + finetune_procap.py.
- Orchestration: scripts/final_species.sh (held-out build) and final_full.sh (full-data build, MS_EXTRA for OOD), scripts/vast/{rent,attach,setup,xfer,runner,train,onstart}.sh, scripts/vast_watch.py, scripts/vast/jobs/.
- Motif work: motifs/ (MoDISCo results, JASPAR matching).
- Submissions: submissions/current (the best file per species), outdated/, README.md with scores.
- Docs: LOG.md (chronological), FINDINGS_2026-12-18.md (consolidated), LITERATURE.md, CROSS_SPECIES.md, this file.

---------------------------------------------------------------------------------------------------

## 12. Checklist for the final write-up

- Project description (task, species, metrics) and the model/loss/training/inference description above (section 2).
- Disclosure: no pretrained weights in any submitted file; ProCapNet used only for experiments (add checkpoint date); training data = provided data only; AI-assisted workflow.
- Results table (section 1) and the per-species calibration notes.
- What worked / did not work (sections 3 and 5) with the dogfish OOD story as the central lesson.
- Reproducibility: list the final ensemble members per species (final_full.sh logs and the build summary files, mirrored model checkpoints in results/ and on the Mac) and the commands in section 11; medalists must provide code, so tidy solution_code/ and commit a README with the exact build commands.
- Before the deadline: verify the last upload per species is the intended file (the rules page may use the last submission per species).
