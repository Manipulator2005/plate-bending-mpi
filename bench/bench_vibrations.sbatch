#!/bin/bash
#SBATCH --job-name=plate2
#SBATCH --partition=c32m384
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mode=${1:?Запускайте bash bench/bench_vibrations.sh}
[[ $(rustc --version) == "${NIEVE_RUST:?}" ]] || { echo "Разные версии Rust на узлах" >&2; exit 1; }
export CARGO_NET_OFFLINE=true
out="$PWD/bench/results/${SLURM_JOB_ID:?}"
mkdir -p bench/results
mkdir "$out"
echo "Режим $mode, результаты $out"
{
    hostname
    rustc --version
    cargo --version
    mpirun --version
    if type module >/dev/null 2>&1; then module list 2>&1; fi
    if [[ -r /proc/self/status ]]; then grep Cpus_allowed_list /proc/self/status; fi
    if command -v lscpu >/dev/null; then lscpu; fi
    if command -v numactl >/dev/null; then numactl --hardware; fi
} > "$out/node.txt"
cp Cargo.lock "$out/"
cp "$INPUT" "$out/input.txt"
{
    echo "job=$SLURM_JOB_ID mode=$mode tasks=$SLURM_NTASKS cpus_per_task=$SLURM_CPUS_PER_TASK"
    printf 'commit=%s\n' "${NIEVE_COMMIT:?}"
    sha256sum Cargo.toml Cargo.lock "$out/input.txt" bench/bench_vibrations.*
    find src tests -type f -name '*.rs' -exec sha256sum {} +
} > "$out/params.txt"
if [[ $mode == full || $mode == short || $mode == test ]]; then
    # Cargo использует тестовые бинарники, собранные до отправки задания.
    cargo test --release --locked --test mpi_vibrations -- --test-threads=1 > "$out/tests.log" 2>&1 || {
        tail -60 "$out/tests.log"; exit 1
    }
    tail -4 "$out/tests.log"
fi
if [[ $mode != test ]]; then
    "${CARGO_TARGET_DIR:?}/bench_vibrations" "$mode" "$CARGO_TARGET_DIR/release/plate-vibration" "$out"
fi
touch "$out/SUCCESS"
echo "Готово $out"

