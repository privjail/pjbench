#!/bin/bash
set -euo pipefail

rootdir=$(cd "$(dirname "$0")/.." && pwd)
outdir=${rootdir}/results/drive_heatmap
# eps=(0.01 0.02 0.05 0.1 0.2 0.5 1.0 2.0 5.0 10.0)
eps=(0.1 1.0 10.0)
N=6

cd "$(dirname "$0")"

uv sync

mkdir -p $outdir

${rootdir}/scripts/show_env.bash > ${outdir}/env.txt

echo
echo "  Drive heatmap with manual DP  "
echo "--------------------------------"
echo

outfile=${outdir}/manual_dp.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run.bash main_manual_dp.py --eps $e | tee -a $outfile
  done
done

echo
echo "  Drive heatmap with PrivJail (normal mode)  "
echo "----------------------------------------------"
echo

outfile=${outdir}/privjail_normal.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run.bash main_privjail.py --eps $e | tee -a $outfile
  done
done

echo
echo "  Drive heatmap with PrivJail (local-isolation mode)  "
echo "------------------------------------------------------"
echo

outfile=${outdir}/privjail_local-isolation.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run_isolated.bash main_privjail.py --eps $e | tee -a $outfile
  done
done

echo
echo "Done!"
echo
