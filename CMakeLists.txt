cmake_minimum_required(VERSION 3.20)
project(open_neural_bus_cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ONB_BUILD_SERVER "Build onb-server (cpp-httplib + nlohmann/json)" ON)
option(ONB_BUILD_TESTS "Build ctest unit and opt-in live tests" ON)
option(ONB_ENABLE_CUDA "Enable ggml CUDA backend (optional, off by default)" OFF)
option(ONB_ENABLE_METAL "Enable ggml Metal backend (optional, off by default)" OFF)

# Keep the default build static and CPU-only for a zero-cost, reproducible build.
if(NOT DEFINED BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)
endif()

# ---------------------------------------------------------------------------
# Pinned upstream llama.cpp (git submodule at v1.2.0, commit
# 7b923e60af99239b876f33c192b736623ab573cf). Zero fork / zero vendored patch.
# ---------------------------------------------------------------------------
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(FATAL_ERROR
        "third_party/llama.cpp is missing. Run: git submodule update --init --recursive")
endif()

set(GGML_CUDA ${ONB_ENABLE_CUDA} CACHE BOOL "" FORCE)
set(GGML_METAL ${ONB_ENABLE_METAL} CACHE BOOL "" FORCE)

set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_TOOLS_INSTALL OFF CACHE BOOL "" FORCE)
set(LLAMA_TESTS_INSTALL OFF CACHE BOOL "" FORCE)

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# Third-party MIT dependencies (pinned tarballs; notices in THIRD_PARTY_NOTICES.md)
# ---------------------------------------------------------------------------
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz
    URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

if(ONB_BUILD_SERVER)
    set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_WOLFSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_MBEDTLS_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_TEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        cpp_httplib
        URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.72.0.tar.gz
        URL_HASH SHA256=9de44ef21c61ed0ab09d2f3d3ee31fb3d51b7c2926c6da4623f409df8ba2f510
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(cpp_httplib)
endif()

# ---------------------------------------------------------------------------
# ONB runtime library
# ---------------------------------------------------------------------------
add_library(onb_runtime STATIC
    src/api.cpp
    src/logprobs.cpp
    src/manifest.cpp
    src/probe.cpp
    src/routing.cpp
    src/runtime.cpp
    src/sha256.cpp
)
set_target_properties(onb_runtime PROPERTIES OUTPUT_NAME onb)
target_include_directories(onb_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(onb_runtime PUBLIC cxx_std_17)
target_link_libraries(onb_runtime PUBLIC llama nlohmann_json::nlohmann_json)
if(NOT MSVC)
    target_compile_options(onb_runtime PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Thin binaries
# ---------------------------------------------------------------------------
add_executable(onb-cli src/cli.cpp)
target_link_libraries(onb-cli PRIVATE onb_runtime)

if(ONB_BUILD_SERVER)
    add_executable(onb-server src/server.cpp)
    target_link_libraries(onb-server PRIVATE onb_runtime httplib::httplib)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(ONB_BUILD_TESTS)
    enable_testing()
    add_executable(onb_unit_tests tests/test_unit.cpp)
    target_link_libraries(onb_unit_tests PRIVATE onb_runtime)
    if(NOT MSVC)
        target_compile_options(onb_unit_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    foreach(case_name manifest_sha256 probe_math routing_gbnf server_api logprobs)
        add_test(NAME unit_${case_name}
                 COMMAND onb_unit_tests --case ${case_name})
    endforeach()

    add_executable(onb_live_gguf_tests tests/test_live_gguf.cpp)
    target_link_libraries(onb_live_gguf_tests PRIVATE onb_runtime)
    if(NOT MSVC)
        target_compile_options(onb_live_gguf_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME live_gguf_smoke COMMAND onb_live_gguf_tests)
    set_tests_properties(live_gguf_smoke PROPERTIES SKIP_RETURN_CODE 77)
endif()
