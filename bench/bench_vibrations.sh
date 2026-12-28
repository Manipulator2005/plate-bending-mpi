#!/usr/bin/env bash
# Головной узел Nieve. Подготовка кэша Cargo и отправка одного задания.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-smoke}
case "$mode" in
    smoke) ranks=2; threads=2 ;;
    full) ranks=8; threads=4 ;;
    test) ranks=5; threads=2 ;;
    restart) ranks=3; threads=${THREADS:-2} ;;
    run) ranks=${RANKS:-3}; threads=${THREADS:-2} ;;
    *) echo "Использование: bash nieve/bench_vibrations.sh [smoke|full|test|restart|run]" >&2; exit 2 ;;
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
export INPUT="${INPUT:-nieve/plate.txt}"
[[ -r "$INPUT" ]] || { echo "Не найден файл $INPUT" >&2; exit 1; }
NIEVE_RUST=$(rustc --version)
export NIEVE_RUST
echo "$NIEVE_RUST"
mpirun --version
cargo fetch --locked --target "$(rustc -vV | sed -n 's/^host: //p')"
job=$(sbatch --parsable --export=ALL --partition="${PARTITION:-c32m384}" \
    --ntasks="$ranks" --cpus-per-task="$threads" nieve/bench_vibrations.sbatch "$mode")
job=${job%%;*}
echo "JOB=$job"
echo "squeue -j $job"
echo "tail -40 plate2-$job.log"
echo "sacct -j $job --format=JobID,State,Elapsed,ExitCode"
echo "ls nieve/results/$job/"
