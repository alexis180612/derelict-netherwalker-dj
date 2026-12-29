#!/bin/sh
cd -P "$(dirname "$0")" || exit 1
status=1
found=no
for python in .venv/bin/python python3 python3.13 python3.12 python3.11 python3.10 python; do
    if "$python" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; then
        found=yes
        "$python" -X utf8 iniciar.py "$@"
        status=$?
        break
    fi
done
if [ "$found" = no ]; then
    printf '%s\n' 'Install Python 3.10 through 3.13 from https://www.python.org/downloads/'
fi
if [ "$status" != 0 ] && [ "$status" != 130 ] && [ -t 0 ]; then
    printf '%s' 'Press Enter to close… '
    read -r reply
fi
exit "$status"
