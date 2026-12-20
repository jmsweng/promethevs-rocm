cmake_minimum_required(VERSION 3.22)
project(promethevs_rocm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PROMETHEVS_ENABLE_HIP "Enable AMD ROCm HIP GPU backend" OFF)
option(PROMETHEVS_ENABLE_TOKENIZERS_CPP "Enable HuggingFace tokenizers-cpp" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(DetectROCm)

find_package(OpenMP)
find_package(Threads REQUIRED)

add_library(promethevs_formats INTERFACE)
target_include_directories(promethevs_formats INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(promethevs_formats INTERFACE
    -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(promethevs_formats INTERFACE OpenMP::OpenMP_CXX)
endif()

add_library(promethevs_storage STATIC
    src/storage/uring_io.cpp
    src/storage/expert_cache.cpp
)
target_link_libraries(promethevs_storage PUBLIC promethevs_formats Threads::Threads)

set(COMPUTE_SOURCES
    src/gpu/cpu_ref_backend.cpp
)
if(PROMETHEVS_ENABLE_HIP)
    list(APPEND COMPUTE_SOURCES
        src/gpu/hip_kernels.hip
        src/gpu/hip_backend.cpp
    )
    set_source_files_properties(src/gpu/hip_kernels.hip src/gpu/hip_backend.cpp PROPERTIES LANGUAGE HIP)
endif()

add_library(promethevs_compute STATIC ${COMPUTE_SOURCES})
target_link_libraries(promethevs_compute PUBLIC promethevs_formats Threads::Threads)
if(PROMETHEVS_ENABLE_HIP)
    target_compile_definitions(promethevs_compute PUBLIC PROMETHEVS_HAS_HIP=1)
    target_link_libraries(promethevs_compute PUBLIC hip::host)
endif()


add_library(promethevs_model STATIC
    src/model/deepseek_v41.cpp
)
target_link_libraries(promethevs_model PUBLIC promethevs_compute promethevs_storage)

add_library(promethevs_tokenizer STATIC
    src/tokenizer/hf_tokenizer.cpp
)
target_link_libraries(promethevs_tokenizer PUBLIC promethevs_formats)
if(PROMETHEVS_ENABLE_TOKENIZERS_CPP)
    include(FetchContent)
    FetchContent_Declare(
        tokenizers_cpp
        GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
        GIT_TAG main
    )
    FetchContent_MakeAvailable(tokenizers_cpp)
    target_compile_definitions(promethevs_tokenizer PUBLIC PROMETHEVS_HAS_TOKENIZERS_CPP=1)
    target_link_libraries(promethevs_tokenizer PUBLIC tokenizers_cpp)
endif()


add_library(promethevs_runtime STATIC
    src/runtime/scf_corrector.cpp
    src/runtime/lane_scheduler.cpp
    src/runtime/state_store.cpp
)
target_link_libraries(promethevs_runtime PUBLIC promethevs_model promethevs_tokenizer)

add_library(promethevs_server_lib STATIC
    src/server/http_server.cpp
)
target_link_libraries(promethevs_server_lib PUBLIC promethevs_formats Threads::Threads)

enable_testing()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/b2pack.cpp")
    add_executable(b2pack tools/b2pack.cpp)
    target_link_libraries(b2pack PRIVATE promethevs_formats)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/planepack.cpp")
    add_executable(planepack tools/planepack.cpp)
    target_link_libraries(planepack PRIVATE promethevs_formats)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/plane_stats.cpp")
    add_executable(plane_stats tools/plane_stats.cpp)
    target_link_libraries(plane_stats PRIVATE promethevs_formats)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_b2_format.cpp")
    add_executable(test_b2_format tests/test_b2_format.cpp)
    target_link_libraries(test_b2_format PRIVATE promethevs_formats)
    add_test(NAME test_b2_format COMMAND test_b2_format)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_plane_restore.cpp")
    add_executable(test_plane_restore tests/test_plane_restore.cpp)
    target_link_libraries(test_plane_restore PRIVATE promethevs_formats)
    add_test(NAME test_plane_restore COMMAND test_plane_restore)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_loaders.cpp")
    add_executable(test_loaders tests/test_loaders.cpp)
    target_link_libraries(test_loaders PRIVATE promethevs_formats)
    add_test(NAME test_loaders COMMAND test_loaders)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_uring_cache.cpp")
    add_executable(test_uring_cache tests/test_uring_cache.cpp)
    target_link_libraries(test_uring_cache PRIVATE promethevs_storage)
    add_test(NAME test_uring_cache COMMAND test_uring_cache)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernels_parity.cpp")
    add_executable(test_kernels_parity tests/test_kernels_parity.cpp)
    target_link_libraries(test_kernels_parity PRIVATE promethevs_compute)
    add_test(NAME test_kernels_parity COMMAND test_kernels_parity)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_model_tiny_parity.cpp")
    add_executable(test_model_tiny_parity tests/test_model_tiny_parity.cpp)
    target_link_libraries(test_model_tiny_parity PRIVATE promethevs_model)
    add_test(NAME test_model_tiny_parity COMMAND test_model_tiny_parity)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tokenizer_parity.cpp")
    add_executable(test_tokenizer_parity tests/test_tokenizer_parity.cpp)
    target_link_libraries(test_tokenizer_parity PRIVATE promethevs_tokenizer)
    add_test(NAME test_tokenizer_parity COMMAND test_tokenizer_parity)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/server/main.cpp")
    add_executable(promethevs-server src/server/main.cpp)
    target_link_libraries(promethevs-server PRIVATE promethevs_server_lib promethevs_runtime)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scf_corrector.cpp")
    add_executable(test_scf_corrector tests/test_scf_corrector.cpp)
    target_link_libraries(test_scf_corrector PRIVATE promethevs_runtime)
    add_test(NAME test_scf_corrector COMMAND test_scf_corrector)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_http_server.cpp")
    add_executable(test_http_server tests/test_http_server.cpp)
    target_link_libraries(test_http_server PRIVATE promethevs_server_lib)
    add_test(NAME test_http_server COMMAND test_http_server)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_1214_compat.cpp")
    add_executable(test_1214_compat tests/test_1214_compat.cpp)
    target_link_libraries(test_1214_compat PRIVATE promethevs_model)
    add_test(NAME test_1214_compat COMMAND test_1214_compat)
endif()
