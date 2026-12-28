#!/usr/bin/env bash
# Запуск из корня plate-bending. Основные расчёты выполняются только через Slurm.
set -euo pipefail
export LC_ALL=C
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f bench/plate-16x16.txt && -f Cargo.toml ]] || {
    echo "Перейдите в корень plate-bending" >&2; exit 1
}
fail() { echo "$*" >&2; exit 1; }

check_job() {
    [[ $1 =~ ^[0-9]+$ ]] || fail "Ожидался номер Slurm"
    local state
    state=$(sacct -n -P -j "$1" --format=JobID,State,ExitCode | awk -F'|' -v j="$1" '$1==j {print $2,$3}')
    [[ $state == "COMPLETED 0:0" ]] || fail "Задание $1 ещё не подтверждено как успешное ($state)"
}

check_history() {
    # Считаем баланс отдельно для каждого непрерывного отрезка.
    awk -v start="$2" -v end="$3" '
        BEGIN {next_step=start}
        $1=="step" {
            if (NF!=16 || $2!=next_step || $4-$2*0.01 > 1e-12 || $2*0.01-$4 > 1e-12) bad=1
            next_step++
            for(i=2;i<=16;i+=2) if($i !~ /^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/) bad=1
            if($14<0 || $10<0) bad=1
            if($14>r) r=$14
            last=$6; w=$8; loss=$10
        }
        $1=="segment" {
            segments++
            if(NF!=9 || $5!=last || $7!=w || $9!=loss) bad=1
            balance=last-$3-w+loss
        }
        END {
            if(bad || next_step!=end+1 || segments!=1) exit 1
            printf "%s  max residual=%.5g  final balance=%.5g\n", FILENAME,r,balance
        }' "$1" || fail "Проверьте историю $1"
}

collect() {
    [[ $# == 2 || $# == 3 ]] || fail "collect FULL_ID RESTART_ID [OPERATORS_ID]"
    check_job "$1"; check_job "$2"
    local full=bench/results/$1 restart=bench/results/$2 dir name
    local files=("$full" "$restart" "plate2-$1.log" "plate2-$2.log")
    for dir in "$full" "$restart"; do
        [[ -f $dir/SUCCESS ]] || fail "Нет $dir/SUCCESS"
        cmp "$dir/input.txt" bench/plate-16x16.txt
        grep -qx 'tau=0.01 steps=200 time=2' "$dir/params.txt"
        grep '^commit=' "$dir/params.txt"
    done
    [[ $(grep '^commit=' "$full/params.txt") == "$(grep '^commit=' "$restart/params.txt")" ]] || fail "Разные версии кода"
    grep -q "mode=full " "$full/params.txt" || fail "Первым укажите номер full"
    grep -q "mode=restart " "$restart/params.txt" || fail "Вторым укажите номер restart"
    grep 'test result: ok. 4 passed; 0 failed' "$full/tests.log"
    awk -F, '
        FNR==1 {next}
        NR==FNR {
            if(NF!=4 || $4<=0 || $3 !~ /^[123]$/ || seen[$1,$2,$3]++) bad=1
            counts[$1,$2]++; n++; next
        }
        {
            if(NF!=4 || counts[$1,$2]!=3 || found[$1,$2]++ || $3<=0 || $4<=0) bad=1
            printf "%s x %s  %.3f s  S=%.3f  E=%.1f%%\n",$1,$2,$3,$4,100*$4/($1*$2)
            m++
        }
        END {if(bad || n!=30 || m!=10 || !found[1,1]) exit 1}
    ' "$full/timings.csv" "$full/summary.csv" || fail "Ожидались 10 конфигураций по 3 повтора"
    for name in p1_t1 p1_t2 p1_t4 p2_t1 p2_t2 p2_t4 p4_t1 p4_t2 p4_t4 p4_t8; do
        check_history "$full/$name.txt" 0 200
        [[ -s $full/$name.bin ]] || fail "Нет $name.bin"
    done
    check_history "$restart/reference.txt" 0 200
    check_history "$restart/first.txt" 0 73
    check_history "$restart/resumed.txt" 74 200
    for name in reference first resumed; do
        [[ -s $restart/$name.bin ]] || fail "Нет $name.bin"
    done
    if [[ $# == 3 ]]; then
        check_job "$3"
        grep -Fxq "$(head -1 "logs/bend-time-$3.params")" <(sed -n 's/^commit=//p' "$full/params.txt") || fail "Операторы измерены на другом коммите"
        awk -F, 'NR>1 {
            if(NF!=14 || ($1!="bending" && $1!="viscous") || seen[$1,$2,$3,$4]++ || $11<=0 || $14>1e-12) bad=1
            count[$1,$4]++
        } END {
            split("64 128 256",sizes," ")
            for(i in sizes) if(count["bending",sizes[i]]!=16 || count["viscous",sizes[i]]!=16) bad=1
            if(NR!=97 || bad) exit 1
        }' "logs/bend-time-$3.csv" || fail "Неполная серия операторов"
        files+=("logs/bend-time-$3.log" "logs/bend-time-$3.csv" "logs/bend-time-$3.params")
    fi
    local archive="bench/results/epoch2-$1-$2${3:+-$3}.tar.gz"
    tar -czf "$archive" "${files[@]}"
    sha256sum "$archive"
}

case ${1:-} in
    collect) shift; collect "$@"; exit ;;
    smoke|run|operators) ;;
    *) fail "Использование: bash $0 smoke | run | operators | collect FULL_ID RESTART_ID [OPERATORS_ID]" ;;
esac
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module purge
module load gnu14/14.2.0 openmpi5/5.0.7 rust/1.99.1 cmake/4.1.2
for tool in sbatch cargo rustc mpirun mpicc cmake patch; do command -v "$tool"; done
git log -1 --oneline
[[ $(git branch --show-current) == epoch2 ]] || fail "Перейдите в ветку epoch2"
git diff --quiet HEAD -- src tests Cargo.toml Cargo.lock bench/bench_vibrations.* bench/bend-time.* bench/plate-16x16.txt || fail "Есть незакоммиченные изменения в расчётах"
if ! git submodule update --init -- course-inmost; then
    fail "Проверьте доступ к course-inmost. Вариант через HTTP указан в FINAL.md"
fi
archive="$here/inmost-f3392cef4cbb4d05b91c5cc94922040637bea4ee.tar.gz"
if [[ -f $archive ]]; then export COURSE_INMOST_ARCHIVE="$archive"; fi
export INMOST_BRIDGE_LIB_DIR="$PWD/course-inmost/build/lib"
bash bench/build-inmost.sh
export LD_LIBRARY_PATH="$INMOST_BRIDGE_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TAU=0.01 REPEATS=3 THREADS=2 LAUNCHER=mpirun PARTITION=c32m384
unset NIEVE_MODULES
case $1 in
    smoke) INPUT=bench/plate.txt bash bench/bench_vibrations.sh smoke ;;
    run)
        export INPUT=bench/plate-16x16.txt
        echo "FULL"
        bash bench/bench_vibrations.sh full
        echo "RESTART"
        bash bench/bench_vibrations.sh restart
        ;;
    operators)
        mkdir -p logs
        export CARGO_TARGET_DIR="$PWD/target" BEND_CELLS="64 128 256"
        cargo build --locked --release --bin bend-time
        job=$(sbatch --parsable --export=ALL bench/bend-time.sbatch)
        job=${job%%;*}
        echo "OPERATORS JOB=$job"
        { git rev-parse HEAD; git submodule status; rustc --version; mpirun --version
          sha256sum target/release/bend-time bench/bend-time.sbatch Cargo.lock
        } > "logs/bend-time-$job.params"
        ;;
esac
