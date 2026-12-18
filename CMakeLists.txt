cmake_minimum_required(VERSION 3.20)
project(dynamic_engram_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
    # Help CMake locate Homebrew libomp when using Apple Clang
    if(EXISTS "/opt/homebrew/opt/libomp")
        list(PREPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/libomp")
        set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
        set(OpenMP_C_LIB_NAMES "omp")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "/opt/homebrew/opt/libomp/lib/libomp.dylib")
    elseif(EXISTS "/usr/local/opt/libomp")
        list(PREPEND CMAKE_PREFIX_PATH "/usr/local/opt/libomp")
        set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include")
        set(OpenMP_C_LIB_NAMES "omp")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "/usr/local/opt/libomp/lib/libomp.dylib")
    endif()
endif()

find_package(OpenMP REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(TARGET_ARCH_FLAGS -O3 -march=gracemont -Wall -Wextra -Wpedantic)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(TARGET_ARCH_FLAGS -O3 -mcpu=native -Wall -Wextra -Wpedantic)
else()
    set(TARGET_ARCH_FLAGS -O3 -Wall -Wextra -Wpedantic)
endif()

add_executable(dynamic_engram_cli
    tools/dynamic_engram_cli.cpp
)
target_include_directories(dynamic_engram_cli PRIVATE src)
target_compile_options(dynamic_engram_cli PRIVATE ${TARGET_ARCH_FLAGS})
target_link_libraries(dynamic_engram_cli PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(dynamic_engram_smoke_test
    tests/dynamic_engram_smoke.test.cpp
)
target_include_directories(dynamic_engram_smoke_test PRIVATE src)
target_compile_options(dynamic_engram_smoke_test PRIVATE ${TARGET_ARCH_FLAGS})
target_link_libraries(dynamic_engram_smoke_test PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(exp5_deltanet_state_arith
    tools/exp5_deltanet_state_arith.cpp
)
target_include_directories(exp5_deltanet_state_arith PRIVATE src)
target_compile_options(exp5_deltanet_state_arith PRIVATE ${TARGET_ARCH_FLAGS})
target_link_libraries(exp5_deltanet_state_arith PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(exp5b_qsa_kv_splice
    tools/exp5b_qsa_kv_splice.cpp
)
target_include_directories(exp5b_qsa_kv_splice PRIVATE src)
target_compile_options(exp5b_qsa_kv_splice PRIVATE ${TARGET_ARCH_FLAGS})
target_link_libraries(exp5b_qsa_kv_splice PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

enable_testing()
add_test(NAME dynamic_engram_smoke COMMAND dynamic_engram_smoke_test)
