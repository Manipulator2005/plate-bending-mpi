#!/usr/bin/env bash
# Собрать замер, убрать старые журналы, поставить задание на Nieve и дождаться его.
#
# Запуск на головном узле, из любого каталога:
#
#     ./bench/bend-time.sh
#
# Журнал появится в logs/bend-time-<номер>.log, строки CSV — в
# logs/bend-time-<номер>.csv; оба будут напечатаны в конце.
# Ctrl-C снимает задание. Если очередь не дождалась BEND_WAIT секунд
# (по умолчанию 3600), задание остаётся в очереди.
#
# BEND_PARTITION — раздел, по умолчанию c32m384.
# BEND_WAIT — сколько секунд ждать завершения.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if ! command -v sbatch >/dev/null 2>&1; then
    echo "bend-time.sh: нет sbatch. Запускайте на головном узле: ssh nieve" >&2
    exit 1
fi
if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/lmod.sh ]; then
    # shellcheck disable=SC1091
    . /etc/profile.d/lmod.sh
fi

partition="${BEND_PARTITION:-c32m384}"
wait_seconds="${BEND_WAIT:-3600}"
[[ "$wait_seconds" =~ ^[1-9][0-9]{0,6}$ ]] || {
    echo "bend-time.sh: BEND_WAIT должен быть целым числом секунд" >&2
    exit 1
}

module purge
module load gnu14/14.2.0 openmpi5/5.0.7 rust/1.99.1
export INMOST_BRIDGE_LIB_DIR="$root/course-inmost/build/lib"
export LD_LIBRARY_PATH="$INMOST_BRIDGE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ! -f "$INMOST_BRIDGE_LIB_DIR/libcourse_inmost.so" ]]; then
    bash bench/build-inmost.sh
fi

mkdir -p logs
shopt -s nullglob
old_logs=(logs/bend-time-*.log)
if [ "${#old_logs[@]}" -gt 0 ]; then
    echo "убираю старые журналы: ${old_logs[*]}"
    rm -f "${old_logs[@]}"
fi

cargo build --locked --release --bin bend-time

job_id=""
cleanup_job() {
    if [ -n "$job_id" ]; then
        echo "снимаю задание $job_id"
        scancel "$job_id" 2>/dev/null || true
        job_id=""
    fi
}
trap 'cleanup_job; exit 130' INT
trap 'cleanup_job; exit 143' TERM

job_id="$(sbatch --parsable --chdir "$root" --partition="$partition" bench/bend-time.sbatch)"
echo "задание $job_id поставлено в раздел $partition"
echo "жду не дольше ${wait_seconds} с; Ctrl-C снимает задание"

deadline=$((SECONDS + wait_seconds))
while true; do
    queue="$(squeue --noheader --jobs="$job_id" || true)"
    [ -n "$queue" ] || break
    if [ "$SECONDS" -ge "$deadline" ]; then
        echo "задание $job_id ещё в очереди. Журнал будет в logs/bend-time-${job_id}.log" >&2
        echo "смотреть: squeue --me; снять: scancel $job_id" >&2
        job_id=""
        exit 0
    fi
    sleep 15
done
finished_id="$job_id"
job_id=""

log="logs/bend-time-${finished_id}.log"
csv="logs/bend-time-${finished_id}.csv"
if [ ! -f "$log" ]; then
    echo "bend-time.sh: задание $finished_id завершилось, журнала $log нет" >&2
    exit 1
fi
echo "--- журнал $log ---"
cat "$log"
if [ -f "$csv" ]; then
    echo "--- результаты $csv ---"
    cat "$csv"
fi
