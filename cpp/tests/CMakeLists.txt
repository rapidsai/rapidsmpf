# =================================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =================================================================================

# ##################################################################################################
# enable testing -----------------------------------------------------------------------------------
# ##################################################################################################
enable_testing()

include(rapids-test)
rapids_test_init()

# Create separate test case for each of this n_ranks
set(nranks_to_run 1 2 3 4 5 8)

# A helper function to create a test case to run each parallelism (defined by n_ranks_to_run).
# TEST_TARGET is the name of the test target (required). This will add len(n_ranks_to_run) test
# cases identified by <TEST_TARGET>_<n_ranks>. NOTE: When running ctest, the TEST_TARGET executable
# should be located in the ./gtests/ directory relative to the PWD.
function(rapidsmpf_mpirun_test_add)
  set(options) # no options
  set(one_value TEST_TARGET)
  set(multi_value) # no multi_value args
  cmake_parse_arguments(_MPIRUN_TEST "${options}" "${one_value}" "${multi_value}" ${ARGN})

  if(NOT DEFINED _MPIRUN_TEST_TEST_TARGET)
    message(FATAL_ERROR "rapidsmpf_mpirun_test_add called without a test prefix")
  endif()

  message(STATUS "Adding mpirun test: ${_MPIRUN_TEST_TEST_TARGET} nranks: ${nranks_to_run}")
  foreach(np IN ITEMS ${nranks_to_run})
    # add the test using the relative path of the target
    rapids_test_add(
      NAME "${_MPIRUN_TEST_TEST_TARGET}_${np}"
      COMMAND mpirun --map-by node --bind-to none -np ${np}
              "$<TARGET_FILE:${_MPIRUN_TEST_TEST_TARGET}>"
      GPUS 0
      INSTALL_COMPONENT_SET testing INSTALL_TARGET ${_MPIRUN_TEST_TEST_TARGET}
    )
  endforeach(np)
endfunction(rapidsmpf_mpirun_test_add)

# test targets are located in ${RAPIDSMPF_BINARY_DIR}/gtests, but ctest working directory would be
# ${RAPIDSMPF_BINARY_DIR}/tests. Therefore, a symlink (${RAPIDSMPF_BINARY_DIR}/tests/gtests ->
# ${RAPIDSMPF_BINARY_DIR}/gtests) is created to seamlessly run ctest from ${RAPIDSMPF_BINARY_DIR}.
file(CREATE_LINK "${RAPIDSMPF_BINARY_DIR}/gtests" "${CMAKE_CURRENT_BINARY_DIR}/gtests" SYMBOLIC)

# Use an object library for test sources to avoid recompiling them for each executable. Unlike
# STATIC libraries, OBJECT libraries always include all their object files when linked, which is
# required for GTest tests that register via global constructors.
add_library(test_sources OBJECT)
set_target_properties(
  test_sources
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             # For std:: support of __int128_t. Can be removed once using cuda::std
             CXX_EXTENSIONS ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
# The tests also include internal headers of the library, see e.g.
# `pausable_thread_loop_internal.hpp`.
target_include_directories(
  test_sources PRIVATE "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src"
)
target_compile_options(
  test_sources PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
                       "$<$<COMPILE_LANGUAGE:CUDA>:${RAPIDSMPF_CUDA_FLAGS}>"
)
target_link_libraries(
  test_sources
  PRIVATE rapidsmpf::rapidsmpf $<$<BOOL:${RAPIDSMPF_HAVE_NUMA}>:numa> maybe_asan
  PUBLIC GTest::gmock GTest::gtest
)
disable_sign_conversion_warning(test_sources)

target_sources(
  test_sources
  PRIVATE test_allgather.cpp
          test_allreduce.cu
          test_buffer.cpp
          test_buffer_resource.cpp
          test_chunk.cpp
          test_communicator.cpp
          test_config.cpp
          test_copy_worker.cpp
          test_cuda_stream.cpp
          test_cupti_monitor.cpp
          test_disk_resource.cpp
          test_error_macros.cpp
          test_host_buffer.cpp
          test_memory_resources.cpp
          test_metadata_payload_exchange.cpp
          test_misc.cpp
          test_pausable_thread_loop.cpp
          test_progress_thread.cpp
          test_rank_topology.cpp
          test_reservation_events.cpp
          test_rmm_resource_adaptor.cpp
          test_shuffler.cpp
          test_shuffler_many_streams.cpp
          test_sparse_alltoall.cpp
          test_spill_events.cpp
          test_spill_manager.cpp
          test_spilling.cpp
          test_statistics.cpp
          test_stream_ordered_timing.cpp
          test_system_info.cpp
          test_utils_string.cpp
)

# if streaming is enabled, add the streaming test sources
if(RAPIDSMPF_HAVE_STREAMING)
  target_sources(
    test_sources
    PRIVATE streaming/test_allgather.cpp
            streaming/test_allreduce.cpp
            streaming/test_channel.cpp
            streaming/test_coro_utils.cpp
            streaming/test_error_handling.cpp
            streaming/test_fanout.cpp
            streaming/test_leaf_actor.cpp
            streaming/test_lineariser.cpp
            streaming/test_memory_reserve_or_wait.cpp
            streaming/test_message.cpp
            streaming/test_partition.cpp
            streaming/test_sparse_alltoall.cpp
            streaming/test_spillable_messages.cpp
            streaming/test_shuffler.cpp
  )
endif()

if(RAPIDSMPF_HAVE_MPI)
  add_executable(mpi_tests main/mpi.cpp)
  target_sources(mpi_tests PRIVATE test_mpi.cpp)
  set_target_properties(
    mpi_tests
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${RAPIDSMPF_BINARY_DIR}/gtests"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               # For std:: support of __int128_t. Can be removed once using cuda::std
               CXX_EXTENSIONS ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
               COMPONENT testing # custom test property, so that this could be searched later
  )
  target_compile_options(
    mpi_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:${RAPIDSMPF_CUDA_FLAGS}>"
  )
  target_link_libraries(
    mpi_tests
    PRIVATE rapidsmpf::rapidsmpf
            GTest::gmock
            GTest::gtest
            $<TARGET_NAME_IF_EXISTS:MPI::MPI_CXX>
            $<TARGET_NAME_IF_EXISTS:conda_env>
            maybe_asan
            test_sources
            $<$<BOOL:${RAPIDSMPF_HAVE_NUMA}>:numa>
  )
  disable_sign_conversion_warning(mpi_tests)

  rapidsmpf_mpirun_test_add(TEST_TARGET mpi_tests)

  if(RAPIDSMPF_HAVE_UCXX)
    add_executable(ucxx_tests main/ucxx.cpp)
    target_sources(ucxx_tests PRIVATE test_ucxx.cpp)
    target_include_directories(ucxx_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    set_target_properties(
      ucxx_tests
      PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${RAPIDSMPF_BINARY_DIR}/gtests"
                 CXX_STANDARD 20
                 CXX_STANDARD_REQUIRED ON
                 # For std:: support of __int128_t. Can be removed once using cuda::std
                 CXX_EXTENSIONS ON
                 CUDA_STANDARD 20
                 CUDA_STANDARD_REQUIRED ON
                 COMPONENT testing # custom test property, so that this could be searched later
    )
    target_compile_options(
      ucxx_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
                         "$<$<COMPILE_LANGUAGE:CUDA>:${RAPIDSMPF_CUDA_FLAGS}>"
    )
    target_link_libraries(
      ucxx_tests
      PRIVATE rapidsmpf::rapidsmpf
              GTest::gmock
              GTest::gtest
              ucxx::ucxx
              $<TARGET_NAME_IF_EXISTS:MPI::MPI_CXX>
              $<TARGET_NAME_IF_EXISTS:conda_env>
              maybe_asan
              test_sources
              $<$<BOOL:${RAPIDSMPF_HAVE_NUMA}>:numa>
    )
    disable_sign_conversion_warning(ucxx_tests)

    rapidsmpf_mpirun_test_add(TEST_TARGET ucxx_tests)
  endif()
endif()

# rrun_tests - Tests for rrun launcher, topology discovery and resource binding functionality. These
# tests must be run with rrun, not via ctest/mpirun. Example: `rrun -n 1 gtests/rrun_tests`
add_executable(
  rrun_tests main/rrun.cpp test_rrun.cpp test_rrun_bind.cpp test_rrun_bootstrap.cpp
             test_rrun_signals.cpp
)
set_target_properties(
  rrun_tests
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${RAPIDSMPF_BINARY_DIR}/gtests"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             # For std:: support of __int128_t. Can be removed once using cuda::std
             CXX_EXTENSIONS ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             COMPONENT testing # custom test property, so that this could be searched later
)
target_compile_options(
  rrun_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
                     "$<$<COMPILE_LANGUAGE:CUDA>:${RAPIDSMPF_CUDA_FLAGS}>"
)
target_link_libraries(
  rrun_tests
  PRIVATE rapidsmpf::rapidsmpf cuCascade::cucascade_topology_discovery GTest::gmock GTest::gtest
          $<TARGET_NAME_IF_EXISTS:conda_env> maybe_asan $<$<BOOL:${RAPIDSMPF_HAVE_NUMA}>:numa>
)
disable_sign_conversion_warning(rrun_tests)
install(
  TARGETS rrun_tests
  DESTINATION bin/tests/librapidsmpf
  COMPONENT testing
  EXCLUDE_FROM_ALL
)

add_executable(single_tests main/single.cpp)

set_target_properties(
  single_tests
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${RAPIDSMPF_BINARY_DIR}/gtests"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             # For std:: support of __int128_t. Can be removed once using cuda::std
             CXX_EXTENSIONS ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             COMPONENT testing # custom test property, so that this could be searched later
)
target_compile_options(
  single_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
                       "$<$<COMPILE_LANGUAGE:CUDA>:${RAPIDSMPF_CUDA_FLAGS}>"
)
target_link_libraries(
  single_tests
  PRIVATE rapidsmpf::rapidsmpf GTest::gmock GTest::gtest $<TARGET_NAME_IF_EXISTS:conda_env>
          $<$<BOOL:${RAPIDSMPF_HAVE_NUMA}>:numa> maybe_asan test_sources
)
target_sources(single_tests PRIVATE test_nvtx.cpp)
disable_sign_conversion_warning(single_tests)
rapids_test_add(
  NAME single_tests
  COMMAND "single_tests"
  INSTALL_COMPONENT_SET testing
)

add_executable(cupti_public_api_test test_cupti_public_api.cpp)
set_target_properties(
  cupti_public_api_test
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${RAPIDSMPF_BINARY_DIR}/gtests"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS ON
             COMPONENT testing
)
target_include_directories(cupti_public_api_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_compile_definitions(cupti_public_api_test PRIVATE RAPIDSMPF_HAVE_CUPTI)
target_compile_options(
  cupti_public_api_test PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>"
)
disable_sign_conversion_warning(cupti_public_api_test)
rapids_test_add(
  NAME cupti_public_api_test
  COMMAND "cupti_public_api_test"
  INSTALL_COMPONENT_SET testing
)

# bootstrap_tests — standalone; compiles bootstrap sources directly so it does not depend on the
# full rapidsmpf library (and its CUDA sources).
add_executable(
  bootstrap_tests
  bootstrap/test_key_validation.cpp
  bootstrap/test_socket_backend.cpp
  main/bootstrap.cpp
  "${PROJECT_SOURCE_DIR}/src/bootstrap/socket_backend.cpp"
  "${PROJECT_SOURCE_DIR}/src/bootstrap/bootstrap.cpp"
  "${PROJECT_SOURCE_DIR}/src/bootstrap/file_backend.cpp"
  "${PROJECT_SOURCE_DIR}/src/bootstrap/utils.cpp"
  "$<$<BOOL:${RAPIDSMPF_HAVE_SLURM}>:${PROJECT_SOURCE_DIR}/src/bootstrap/slurm_backend.cpp>"
)
set_target_properties(
  bootstrap_tests
  PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${RAPIDSMPF_BINARY_DIR}/gtests>"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             COMPONENT testing
)
target_include_directories(
  bootstrap_tests PRIVATE "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
)
target_compile_options(bootstrap_tests PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${RAPIDSMPF_CXX_FLAGS}>")
target_compile_definitions(
  bootstrap_tests PRIVATE $<$<BOOL:${RAPIDSMPF_HAVE_SLURM}>:RAPIDSMPF_HAVE_SLURM>
)
target_link_libraries(
  bootstrap_tests PRIVATE GTest::gmock GTest::gtest $<TARGET_NAME_IF_EXISTS:conda_env> maybe_asan
                          $<TARGET_NAME_IF_EXISTS:PMIx::PMIx> ${CMAKE_DL_LIBS}
)
rapids_test_add(
  NAME bootstrap_tests
  COMMAND "bootstrap_tests"
  INSTALL_COMPONENT_SET testing
)

rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/tests/librapidsmpf)
