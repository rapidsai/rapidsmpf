#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# This script sets up the test environment and runs compute-sanitizer on librapidsmpf tests
# Usage: ./test_cpp_sanitizer.sh [--use-published-packages] TOOL[,TOOL...] TEST_NAME [additional gtest args...]
# Example: ./test_cpp_sanitizer.sh memcheck,racecheck,synccheck single_tests
# Example: ./test_cpp_sanitizer.sh --use-published-packages racecheck single_tests

use_published_packages=false
if [[ "${1:-}" == "--use-published-packages" ]]; then
  use_published_packages=true
  shift
fi
if [ $# -lt 2 ]; then
  echo "Usage: $0 [--use-published-packages] TOOL[,TOOL...] TEST_NAME [additional gtest args...]" >&2
  exit 1
fi

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

channel_args=()
if [[ "${use_published_packages}" == false ]]; then
  CPP_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_cpp librapidsmpf rapidsmpf --cuda "${RAPIDS_CUDA_VERSION}")")
  channel_args+=(--prepend-channel "${CPP_CHANNEL}")
fi

rapids-logger "Generate C++ testing dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_cpp \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch)" \
  "${channel_args[@]}" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

rapids-print-env

rapids-logger "Check GPU usage"
nvidia-smi

exec "${SCRIPT_DIR}/run_compute_sanitizer_test.sh" "$@"
