#!/bin/sh
# Ночной сбор под VPN: второй проход по сайтам «Сведений» и его повтор.
# Повтор первого прохода (--retry) и профили госуслуг уже собраны — при необходимости запускать отдельно.
# --test — по 60 сайтов, чтобы проверить, что всё запускается.
# Запуск: caffeinate -i sh scripts/scraping-sites/night_run.sh [--test] 2>&1 | tee -a ~/vk_night.log
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SVEDEN="$ROOT/scripts/scraping-sites/get_sveden.py"
if [ "$1" = "--test" ]; then TEST="--test"; fi

run() {
    echo "=== $(date '+%H:%M:%S') старт: $*"
    python3.11 "$@"
    echo "=== $(date '+%H:%M:%S') конец (код $?): $*"
}

run "$SVEDEN" --discover $TEST
run "$SVEDEN" --discover --retry $TEST
