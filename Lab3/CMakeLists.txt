cmake_minimum_required(VERSION 3.9)
project(LAB2 CXX)

set(CMAKE_C_STANDARD 11)
# set(CMAKE_CXX_FLAGS "-O")

include_directories(include)


find_package(OpenMP REQUIRED)

add_library(shellSort SHARED ./src/ShellSort.cpp)
add_library(parallelShellSort SHARED ./src/ParallelShellSort.cpp)
add_library(hybridShellSort SHARED ./src/HybridShellSort.cpp)
add_library(threadsShellSort SHARED ./src/ThreadsShellSort.cpp)
add_library(threadsStaticShellSort SHARED ./src/ThreadsStaticShellSort.cpp)

target_link_libraries(parallelShellSort PUBLIC OpenMP::OpenMP_CXX)
target_link_libraries(hybridShellSort PUBLIC OpenMP::OpenMP_CXX)