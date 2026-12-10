cmake_minimum_required(VERSION 4.3)
project(AIMLDL LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_executable(AIMLDL
#        chineseSpy/intro.cpp
        chineseSpy/Matrix.tpp
        chineseSpy/Matrix.cpp
        chineseSpy/main.cpp
#        chineseSpy/helloAlice.cu
        #        chineseSpy/Matrix.cpp
#        chineseSpy/main.h
#        chineseSpy/Matrix.hpp
#        chineseSpy/main.cpp)
)
add_executable(INTRO
        chineseSpy/intro.cpp
)


pybind11_add_module(backend
    chineseSpy/Matrix.cpp
        chineseSpy/Matrix.hpp
        chineseSpy/Matrix.tpp
        chineseSpy/helloAlice.cu
)

add_executable(JENSEN
    chineseSpy/helloAlice.cu
        chineseSpy/Matrix.cpp
        chineseSpy/Matrix.hpp
        chineseSpy/Matrix.tpp
)

target_link_libraries(JENSEN PRIVATE pybind11::headers)