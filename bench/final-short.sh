#!/usr/bin/env bash
# Короткий финальный прогон на Nieve. Только тесты MPI, пять конфигураций и перезапуск.
# Запуск из корня репозитория на головном узле: bash bench/final-short.sh
set -euo pipefail
export LC_ALL=C
[[ -f bench/plate-16x16.txt && -f Cargo.toml ]] || {
    echo "Перейдите в корень plate-bending" >&2
    exit 1
}
fail() { echo "$*" >&2; exit 1; }

type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module purge
module load gnu14/14.2.0 openmpi5/5.0.7 rust/1.99.1 cmake/4.1.2
for tool in sbatch cargo rustc mpirun mpicc cmake; do command -v "$tool" >/dev/null; done
git log -1 --oneline
[[ $(git branch --show-current) == epoch2 ]] || fail "Перейдите в ветку epoch2"
git diff --quiet HEAD -- src tests Cargo.toml Cargo.lock bench || fail "Есть незакоммиченные изменения"
git submodule update --init -- course-inmost
export INMOST_BRIDGE_LIB_DIR="$PWD/course-inmost/build/lib"
bash bench/build-inmost.sh
export LD_LIBRARY_PATH="$INMOST_BRIDGE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export INPUT=bench/plate-16x16.txt TAU=0.01 REPEATS=3 THREADS=2 LAUNCHER=mpirun PARTITION=c32m384
unset NIEVE_MODULES

echo "SHORT"
bash bench/bench_vibrations.sh short
echo "RESTART"
bash bench/bench_vibrations.sh restart
echo "После COMPLETED 0:0 смотрите bench/results/<JOB>/summary.csv, tests.log и SUCCESS"
echo "Перезапуск: bench/results/<JOB>/reference.txt, first.txt, resumed.txt"
