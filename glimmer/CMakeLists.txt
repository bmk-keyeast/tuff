# The card engine: C++20 against an installed tt-metal (>= v0.84, its .deb packages), and nothing else.
#   cmake -S glimmer -B build && cmake --build build -j
cmake_minimum_required(VERSION 3.22)
project(glimmer CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(TT-NN REQUIRED)
find_package(OpenMP REQUIRED)
add_executable(probe probe.cpp mpi_stub.cpp)
target_link_libraries(probe PRIVATE TTNN::TTNN OpenMP::OpenMP_CXX)
target_compile_options(probe PRIVATE -march=haswell)
