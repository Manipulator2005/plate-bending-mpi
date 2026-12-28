#!/usr/bin/env bash
# Головной узел Nieve. Сборка бинарников и отправка одного задания.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-smoke}
case "$mode" in
    smoke) ranks=2; threads=2 ;;
    full) ranks=8; threads=4 ;;
    # Тест distributed_kernels запускает mpirun -n 5. Четырёх задач Slurm для этого мало.
    # 8 × 4 даёт те же 32 ядра, что и конфигурация 4 × 8, и восемь слотов MPI.
    short) ranks=8; threads=4 ;;
    test) ranks=5; threads=2 ;;
    restart) ranks=3; threads=${THREADS:-2} ;;
    run) ranks=${RANKS:-3}; threads=${THREADS:-2} ;;
    *) echo "Использование: bash bench/bench_vibrations.sh [smoke|short|full|test|restart|run]" >&2; exit 2 ;;
esac
for value in "$ranks" "$threads" "${REPEATS:-3}"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Требуется положительное целое число: $value" >&2; exit 2; }
done
command -v sbatch >/dev/null || { echo "Нужен sbatch на головном узле Nieve" >&2; exit 1; }
if [[ -n ${NIEVE_MODULES:-} ]]; then
    read -ra modules <<< "$NIEVE_MODULES"
    module load "${modules[@]}"
fi
if ! command -v cargo >/dev/null; then export PATH="$HOME/.cargo/bin:$PATH"; fi
for tool in cargo rustc mpicc mpirun; do
    command -v "$tool" || { echo "Проверьте модули курса для $tool" >&2; exit 1; }
done
export INMOST_BRIDGE_LIB_DIR="${INMOST_BRIDGE_LIB_DIR:-$PWD/course-inmost/build/lib}"
if [[ ! -f "$INMOST_BRIDGE_LIB_DIR/libcourse_inmost.so" ]]; then
    bash bench/build-inmost.sh
fi
export LD_LIBRARY_PATH="$INMOST_BRIDGE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export INPUT="${INPUT:-bench/plate.txt}"
[[ -r "$INPUT" ]] || { echo "Не найден файл $INPUT" >&2; exit 1; }
NIEVE_RUST=$(rustc --version)
NIEVE_COMMIT=$(git rev-parse HEAD)
export NIEVE_RUST NIEVE_COMMIT
echo "$NIEVE_RUST"
mpirun --version
export CARGO_TARGET_DIR="$PWD/target/bench"
if [[ $mode == full || $mode == short || $mode == test ]]; then
    cargo test --release --locked --no-run \
        --test mpi_vibrations --test mpi_bending --test mpi_errors --test mpi_operator
fi
if [[ $mode != test ]]; then
    cargo build --release --locked --bin plate-vibration
    rustc --edition=2024 -O bench/bench_vibrations.rs -o "$CARGO_TARGET_DIR/bench_vibrations"
fi
job=$(sbatch --parsable --export=ALL --partition="${PARTITION:-c32m384}" \
    --ntasks="$ranks" --cpus-per-task="$threads" bench/bench_vibrations.sbatch "$mode")
job=${job%%;*}
echo "JOB=$job"
echo "squeue -j $job"
echo "tail -40 plate2-$job.log"
echo "sacct -j $job --format=JobID,State,Elapsed,ExitCode"
echo "ls bench/results/$job/"


