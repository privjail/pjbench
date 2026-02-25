#!/bin/bash
set -euo pipefail

rootdir=$(cd "$(dirname "$0")/.." && pwd)
outdir=${rootdir}/results/aim
# eps=(0.01 0.02 0.05 0.1 0.2 0.5 1.0 2.0 5.0 10.0)
eps=(0.1 1.0 10.0)
N=5

cd "$(dirname "$0")/mbi/mechanisms"

uv sync

mkdir -p $outdir

${rootdir}/scripts/show_env.bash > ${outdir}/env.txt

echo
echo "  AIM (original implementation)  "
echo "---------------------------------"
echo

outfile=${outdir}/original.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run.bash aim.py --epsilon $e | tee -a $outfile
  done
done

echo
echo "  AIM (PrivJail; normal mode)  "
echo "-------------------------------"
echo

outfile=${outdir}/privjail_normal.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run.bash aim_pj.py --epsilon $e | tee -a $outfile
  done
done

echo
echo "  AIM (PrivJail; local-isolation mode)  "
echo "----------------------------------------"
echo

outfile=${outdir}/privjail_local-isolation.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for e in "${eps[@]}"; do
    ${rootdir}/scripts/run_isolated.bash aim_pj.py --epsilon $e | tee -a $outfile
  done
done

echo
echo "Done!"
echo
