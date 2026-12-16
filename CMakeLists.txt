cmake_minimum_required(VERSION 3.20)
project(dynamic_engram_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

set(GRACEMONT_FLAGS -O3 -march=gracemont -Wall -Wextra -Wpedantic)

add_executable(dynamic_engram_cli
    tools/dynamic_engram_cli.cpp
)
target_include_directories(dynamic_engram_cli PRIVATE src)
target_compile_options(dynamic_engram_cli PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(dynamic_engram_cli PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

add_executable(dynamic_engram_smoke_test
    tests/dynamic_engram_smoke.test.cpp
)
target_include_directories(dynamic_engram_smoke_test PRIVATE src)
target_compile_options(dynamic_engram_smoke_test PRIVATE ${GRACEMONT_FLAGS})
target_link_libraries(dynamic_engram_smoke_test PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} pthread)

enable_testing()
add_test(NAME dynamic_engram_smoke COMMAND dynamic_engram_smoke_test)
