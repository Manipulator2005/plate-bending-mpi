#!/bin/bash
# Замер распределённого умножения на одном узле c32m384.
# Ставится скриптом scripts/bend-time.sh, вручную не нужен.
#
# Узел целиком: 32 ядра на двух NUMA-узлах, по два логических процессора
# на ядро, всего 64. Логические процессоры выдаются целыми ядрами, поэтому
# ранг с T потоками заказывает 2T процессоров и получает T физических ядер;
# bend-time закрепляет по потоку за ядром и сверяет это с sched_getcpu.
# --distribution=block:block кладёт ядра одного ранга подряд, на один
# NUMA-узел, пока они там помещаются.
#
# Строки CSV пишутся в logs/bend-time-<номер>.csv, всё остальное — в журнал.
#SBATCH --job-name=bend-time
#SBATCH --partition=c32m384
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00
#SBATCH --output=logs/bend-time-%j.log
#SBATCH --error=logs/bend-time-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

module purge
module load gnu14 openmpi5
export PATH="${HOME}/.cargo/bin:${PATH}"
export INMOST_BRIDGE_LIB_DIR="$PWD/course-inmost/build/lib"
export LD_LIBRARY_PATH="$INMOST_BRIDGE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

bin=./target/release/bend-time
[ -x "$bin" ] || { echo "нет $bin; соберите заранее на головном узле" >&2; exit 1; }

csv="logs/bend-time-${SLURM_JOB_ID:?}.csv"
cells_list="${BEND_CELLS:-64 128 256}"

echo "узел: $(hostname), задание ${SLURM_JOB_ID}"
sed -n '/Cpus_allowed_list/p' /proc/self/status
lscpu | grep -E '^(Model name|Socket|Core|Thread|NUMA)' || true
echo "сетки: ${cells_list}"
"$bin" --header > "$csv"

run() {
    local np="$1"
    local threads="$2"
    local cells
    for cells in $cells_list; do
        echo "== np=${np} threads=${threads} cells=${cells}"
        srun --mpi=pmix --ntasks="$np" --cpus-per-task=$((2 * threads)) \
            --cpu-bind=cores --distribution=block:block \
            "$bin" --threads "$threads" --cells "$cells" >> "$csv"
    done
}

# Только потоки: один ранг.
for threads in 1 2 4 8 16 32; do
    run 1 "$threads"
done
# Только процессы: по потоку на ранг.
for np in 2 4 8 16 32; do
    run "$np" 1
done
# Те же 16 и 32 ядра, поделённые между процессами и потоками.
run 2 8
run 4 4
run 8 2
run 2 16
run 4 8

echo "CSV: $csv"
