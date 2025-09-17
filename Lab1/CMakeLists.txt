cmake_minimum_required(VERSION 3.9)
project(LAB1 C)

set(CMAKE_C_STANDARD 11)

include_directories(include)


find_package(OpenMP REQUIRED)

add_library(maxArray SHARED ./src/maxArray.c)
target_link_libraries(maxArray PUBLIC OpenMP::OpenMP_C)

add_executable(run ./src/lab1.c)
target_link_libraries(run PRIVATE maxArray)