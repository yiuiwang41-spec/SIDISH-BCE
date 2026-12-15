#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
if [[ ${1:-} == --config ]]; then
    export SIDISH_CONFIG="$2"
    shift 2
fi
case "${1:-full}" in
    full) "$sidish_python" "$sidish_repo/scripts/init.py"
          "$sidish_python" "$sidish_repo/scripts/dispatch.py"
          "$sidish_python" "$sidish_repo/scripts/report.py" ;;
    init|train|report|qc|terminal|collect|perturb|test)
          stage="$1"; shift
          case "$stage" in
            train) script=scripts/dispatch.py ;;
            terminal|collect) script="followup_41042/$stage.py" ;;
            test) script=scripts/test_v2.py ;;
            *) script="scripts/$stage.py" ;;
          esac
          "$sidish_python" "$sidish_repo/$script" "$@" ;;
    *) printf '%s\n' 'Usage: run_local.sh [--config PATH] [full|init|train|report|qc|terminal|collect|perturb|test]' >&2
       exit 2 ;;
esac
