cmake_minimum_required(VERSION 3.9)
project(LAB2 C)

set(CMAKE_C_STANDARD 11)

include_directories(include)


find_package(OpenMP REQUIRED)

add_library(findElem SHARED ./src/findElem.c)
add_library(findElemMin SHARED ./src/findElemMin.c)
add_library(findElemBreak SHARED ./src/findElemBreak.c)

target_link_libraries(findElem PUBLIC OpenMP::OpenMP_C)
target_link_libraries(findElemMin PUBLIC OpenMP::OpenMP_C)
target_link_libraries(findElemBreak PUBLIC OpenMP::OpenMP_C)

add_executable(run ./src/lab2.c)
target_link_libraries(run PRIVATE findElem)