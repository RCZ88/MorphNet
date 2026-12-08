cmake_minimum_required(VERSION 4.3)
project(AIMLDL LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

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

add_executable(JENSEN
    chineseSpy/helloAlice.cu
        chineseSpy/Matrix.cpp
        chineseSpy/Matrix.hpp
        chineseSpy/Matrix.tpp
)