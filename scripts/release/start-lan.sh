#!/bin/sh
exec sh "$(dirname "$0")/start.sh" --host 0.0.0.0 "$@"
