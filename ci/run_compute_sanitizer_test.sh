#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# This script runs compute-sanitizer on a single librapidsmpf test executable
# Usage: ./run_compute_sanitizer_test.sh TOOL[,TOOL...] TEST_NAME [additional gtest args...]
# Example: ./run_compute_sanitizer_test.sh memcheck,racecheck,synccheck single_tests
# Example: ./run_compute_sanitizer_test.sh racecheck single_tests --gtest_filter=ShufflerTest.*

if [ $# -lt 2 ]; then
  echo "Usage: $0 TOOL[,TOOL...] TEST_NAME [additional gtest args...]" >&2
  echo "  TOOL: compute-sanitizer tool (memcheck, racecheck, initcheck, synccheck)" >&2
  echo "  TEST_NAME: librapidsmpf test name (e.g., single_tests)" >&2
  exit 1
fi

case "${1}" in
  ''|,*|*,|*,,*)
    echo "Error: Expected a nonempty comma-separated list of sanitizer tools" >&2
    exit 1
    ;;
esac
IFS=, read -r -a tools <<< "${1}"
TEST_NAME="${2}"
shift 2

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
installed_test="${INSTALL_PREFIX:-${CONDA_PREFIX:-/usr}}/bin/tests/librapidsmpf/${TEST_NAME}"
devcontainer_test="${SCRIPT_DIR}/../cpp/build/latest/gtests/${TEST_NAME}"
if [[ -x "${installed_test}" ]]; then
  TEST_EXECUTABLE="${installed_test}"
elif [[ -x "${devcontainer_test}" ]]; then
  TEST_EXECUTABLE="${devcontainer_test}"
else
  echo "Error: Test executable not found or not executable. Searched:" >&2
  echo "  - ${installed_test}" >&2
  echo "  - ${devcontainer_test}" >&2
  exit 1
fi

run_sanitizer() {
  local tool="${1}"
  shift
  local args=(--tool "${tool}" --error-exitcode=1)
  case "${tool}" in
    memcheck)
      args+=(
        --track-stream-ordered-races=all
        --suppressions "${SCRIPT_DIR}/memcheck-suppressions.xml"
      )
      ;;
    racecheck|initcheck|synccheck)
      args+=(--force-blocking-launches)
      ;;
    *)
      echo "Error: Unsupported compute-sanitizer tool: ${tool}" >&2
      return 1
      ;;
  esac

  echo "Running compute-sanitizer --tool ${tool} on ${TEST_NAME}"
  local status=0
  compute-sanitizer \
    "${args[@]}" \
    "./${TEST_NAME##*/}" \
    --gtest_filter=-CuptiMonitorTest.* \
    "$@" || status=$?
  echo "compute-sanitizer --tool ${tool} on ${TEST_NAME} exiting with value: ${status}"
  return "${status}"
}

cd "$(dirname "${TEST_EXECUTABLE}")"
exit_code=0

# Each tool needs its own invocation. Keep running after failures, but fail CI
# if any of the tools failed.
for tool in "${tools[@]}"; do
  run_sanitizer "${tool}" "$@" || exit_code=$?
done
exit "${exit_code}"
