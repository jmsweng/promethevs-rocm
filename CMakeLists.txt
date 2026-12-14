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

add_library(promethevs_formats INTERFACE)
target_include_directories(promethevs_formats INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(promethevs_formats INTERFACE
    -O3 -mavx2 -mfma -mbmi2 -mf16c -Wall -Wextra
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(promethevs_formats INTERFACE OpenMP::OpenMP_CXX)
endif()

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
