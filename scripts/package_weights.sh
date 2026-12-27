#!/bin/bash
# Collect the member checkpoints of the five submitted ensembles into one folder per species (for upload to Hugging Face).
# usage: DATA_HOST=<ssh alias holding epic/runs> bash scripts/package_weights.sh OUT_DIR
set -eu; OUT=${1:?out dir}; H=${DATA_HOST:?set DATA_HOST}; RUNS='~/EPIC/work/epic/runs'
declare -A M
M[moth_ilPloInte3.2]="ilPloInte3.2_combo2nbfull_s{0,1,2,4,5,6}_st192000"
M[milkweed_bug_Ofas_2.0]="Ofas_2.0_combo2nbwfull_s{0,1,2,3}_st288000 Ofas_2.0_combo2nbxlfull_s{0,1}_st288000"
M[oyster_cgigas_uk_roslin_v1]="cgigas_uk_roslin_v1_combo2nbwfull_s{0,1,2,3,4,5,6,7}_st192000 cgigas_uk_roslin_v1_combo2nbxlfull_s{0,1,2,3,4}_st192000"
M[octopus_ASM119413v2]="ASM119413v2_widenb_s{0,1,2,3,4}_st288000 ASM119413v2_combo2nbw_s0_st96000 ASM119413v2_wide_s{0,1}_st288000 ASM119413v2_xlnb_s0_st288000 ASM119413v2_widenb_s{5,6}_st576000"
M[dogfish_sSquSuc5.hap2]="sSquSuc5.hap2_xlfull_s{0,1,2,3,4}_st288000 sSquSuc5.hap2_widefull_s{0,1,2,3}_st288000 sSquSuc5.hap2_xlfull64_s{0,1}_st48000 sSquSuc5.hap2_widefull64_s{0,1}_st48000 sSquSuc5.hap2_widenb_s{0,2,3}_st288000 sSquSuc5.hap2_xlnb_s{0,1}_st288000 sSquSuc5.hap2_xxlnb_s0_st288000 sSquSuc5.hap2_xlhn_s{0,1}_st48000 sSquSuc5.hap2_widehn_s0_st48000 sSquSuc5.hap2_xxlhn_s0_st48000"
for sp in "${!M[@]}"; do
  mkdir -p "$OUT/$sp"; : > "$OUT/$sp/MANIFEST.txt"
  for pat in ${M[$sp]}; do for run in $(eval echo $pat); do
    ssh $H "cat $RUNS/$run/ckpt.pt" > "$OUT/$sp/$run.pt"; sz=$(stat -c%s "$OUT/$sp/$run.pt"); rs=$(ssh $H "stat -c%s $RUNS/$run/ckpt.pt")
    [ "$sz" = "$rs" ] || { echo "SIZE MISMATCH $run $sz $rs"; exit 1; }; echo "$run.pt $sz" >> "$OUT/$sp/MANIFEST.txt"
  done; done
  echo "$sp: $(wc -l < $OUT/$sp/MANIFEST.txt) members"
done
