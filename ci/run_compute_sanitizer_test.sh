#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# This script runs compute-sanitizer on a single librapidsmpf test executable
# Usage: ./run_compute_sanitizer_test.sh TOOL_NAME TEST_NAME [additional gtest args...]
# Example: ./run_compute_sanitizer_test.sh memcheck single_tests
# Example: ./run_compute_sanitizer_test.sh racecheck single_tests --gtest_filter=ShufflerTest.*

if [ $# -lt 2 ]; then
  echo "Usage: $0 TOOL_NAME TEST_NAME [additional gtest args...]" >&2
  echo "  TOOL_NAME: compute-sanitizer tool (memcheck, racecheck, initcheck, synccheck)" >&2
  echo "  TEST_NAME: librapidsmpf test name (e.g., single_tests)" >&2
  exit 1
fi

TOOL_NAME="${1}"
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

SANITIZER_ARGS=(--tool "${TOOL_NAME}" --error-exitcode=1)
case "${TOOL_NAME}" in
  memcheck)
    SANITIZER_ARGS+=(
      --track-stream-ordered-races=all
      --suppressions "${SCRIPT_DIR}/memcheck-suppressions.xml"
    )
    ;;
  racecheck|initcheck|synccheck)
    SANITIZER_ARGS+=(--force-blocking-launches)
    ;;
  *)
    echo "Error: Unsupported compute-sanitizer tool: ${TOOL_NAME}" >&2
    exit 1
    ;;
esac

cd "$(dirname "${TEST_EXECUTABLE}")"
echo "Running compute-sanitizer --tool ${TOOL_NAME} on ${TEST_NAME}"
exit_code=0
compute-sanitizer \
  "${SANITIZER_ARGS[@]}" \
  "./$(basename "${TEST_EXECUTABLE}")" \
  --gtest_filter=-CuptiMonitorTest.* \
  "$@" || exit_code=$?

echo "compute-sanitizer --tool ${TOOL_NAME} on ${TEST_NAME} exiting with value: ${exit_code}"
exit "${exit_code}"
