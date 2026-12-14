cmake_minimum_required(VERSION 4.3)

project(AIMLDL LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Python and pybind11
set(PYBIND11_FINDPYTHON ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)


# Main C++ executable
add_executable(AIMLDL
        chineseSpy/Matrix.cpp
        chineseSpy/main.cpp
)

target_include_directories(AIMLDL PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/chineseSpy
)


# Intro executable
add_executable(INTRO
        chineseSpy/intro.cpp
)


# Python extension module
pybind11_add_module(backend
        chineseSpy/bridge.cpp
        chineseSpy/Matrix.cpp
        chineseSpy/helloAlice.cu
)

target_include_directories(backend PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/chineseSpy
)


# CUDA executable
add_executable(JENSEN
        chineseSpy/helloAlice.cu
        chineseSpy/Matrix.cpp
)

target_include_directories(JENSEN PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/chineseSpy
)
target_compile_options(backend PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-std=c++23>
)

target_compile_options(JENSEN PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-std=c++23>
)

# CMake 4.3 pairs the CUDA dialect with CXX_STANDARD_REQUIRED, which makes
# CUDA23 mandatory even though CMake has no CUDA23 flag mapped.  Do not let
# CMake enforce the CUDA dialect; -std=c++23 is passed explicitly above.
set_target_properties(backend JENSEN PROPERTIES CUDA_STANDARD_REQUIRED OFF)