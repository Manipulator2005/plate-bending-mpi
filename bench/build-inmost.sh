#!/usr/bin/env bash
# Сборка версии из подмодуля на головном узле или локально.
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init -- course-inmost
if [[ $(uname -s) == Darwin && -z ${CXX:-} ]]; then
    # libc++ Apple Clang не принимает итераторы этой версии INMOST.
    export CC=gcc-16 CXX=g++-16
fi
args=(-DCMAKE_BUILD_TYPE=Release)
if [[ -n ${COURSE_INMOST_ARCHIVE:-} ]]; then
    args+=("-DCOURSE_INMOST_ARCHIVE=$COURSE_INMOST_ARCHIVE")
fi
cmake -S course-inmost -B course-inmost/build "${args[@]}"
cmake --build course-inmost/build --target course_inmost --parallel "${JOBS:-4}"
