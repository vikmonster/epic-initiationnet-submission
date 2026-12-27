# Cross-species similarity of initiators and initiated regions (2026-11-21)
Source: scripts/sim_species.py on TRAINING positives (top 20k per species by count, strand-aware windows centred on the initiating base); results/sim_species.json.
Pearson similarity of enrichment profiles vs genome background:

| set | moth | milkweed | oyster | octopus | dogfish |
|---|---|---|---|---|---|
| initiator dinucleotide (-1,0): moth row | 1 | .94 | .90 | .86 | .94 |
| position-specific base log-odds -40..+40: range across pairs | .82 - .93 | | | | |
| 6-mer enrichment -60..+40: oyster-octopus .73, oyster-dogfish .78, octopus-dogfish .76; milkweed-dogfish .64, milkweed-oyster .60, milkweed-octopus .57; moth vs others .39-.45 | | | | | |

Reading: the core initiator grammar (YR initiator fraction .65-.82, base log-odds around the start) is shared by all five species (r .82-.95); the broader k-mer context clusters oyster+octopus+dogfish (r .73-.78, the GC-richer, mollusc/shark group) while the two insects are the outliers (moth r .39-.45 to everyone). This matches the model-level CKA map (oyster-dogfish .74, oyster-octopus .70, moth-milkweed .69). Our earlier multi-species trunk (moth+oyster+milkweed, 35-52% worse) pooled the LEAST similar species; pooling the similar group {oyster, octopus, dogfish} with species-specific heads is untested. train_ms.py now supports --nb (per-species dispersion).
