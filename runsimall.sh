#!/usr/bin/env bash
# Linux launcher: all cars + obstacles
cd "$(dirname "$(readlink -f "$0")")" && exec ./runsimall "$@"
