#!/bin/bash
set -euo pipefail

rootdir=$(cd "$(dirname "$0")/.." && pwd)
outdir=${rootdir}/results/dpsgd
N=1

# configs=(
#   "--pca-sigma 16 --sgd-sigma 8 --eps 0.5 --delta 1e-5"
#   "--pca-sigma  7 --sgd-sigma 4 --eps 2.0 --delta 1e-5"
#   "--pca-sigma  4 --sgd-sigma 2 --eps 8.0 --delta 1e-5"
# )

configs=(
  "--pca-sigma 7 --sgd-sigma 4 --eps 2.0 --delta 1e-5 --num-steps 30000"
)

cd "$(dirname "$0")"

uv sync

mkdir -p $outdir

${rootdir}/scripts/show_env.bash > ${outdir}/env.txt

echo
echo "  DP-SGD with manual DP  "
echo "-------------------------"
echo

outfile=${outdir}/manual_dp.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for conf in "${configs[@]}"; do
    ${rootdir}/scripts/run.bash main_manual_dp.py $conf | tee -a $outfile
  done
done

echo
echo "  DP-SGD with PrivJail (normal mode)  "
echo "--------------------------------------"
echo

outfile=${outdir}/privjail_normal.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for conf in "${configs[@]}"; do
    ${rootdir}/scripts/run.bash main_privjail.py $conf | tee -a $outfile
  done
done

echo
echo "  DP-SGD with PrivJail (local-isolation mode)  "
echo "-----------------------------------------------"
echo

outfile=${outdir}/privjail_local-isolation.txt
echo > $outfile
for i in $(seq 0 $((N - 1))); do
  for conf in "${configs[@]}"; do
    ${rootdir}/scripts/run_isolated.bash main_privjail.py $conf | tee -a $outfile
  done
done

echo
echo "Done!"
echo
