#!/usr/bin/env bash
# Linux launcher: main car only
cd "$(dirname "$(readlink -f "$0")")" && exec ./runsim "$@"
