#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if /usr/bin/curl -fsS --max-time 2 http://127.0.0.1:8773/ | grep -q '<title>InkSep'; then
    open http://127.0.0.1:8773/
else
    exec .venv-train/bin/python inksep_web.py
fi
