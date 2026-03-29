cmake_minimum_required(VERSION 3.16)
project(ggml-ann VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- ggml-ann options ----

option(GANN_BUILD_TESTS "Build ggml-ann tests" ON)

# ---- GGML backend options ----
# These are forwarded directly to GGML's CMake.
# Usage: cmake -B build -DGGML_CUDA=ON -DGGML_VULKAN=ON ...
#
# Common options:
#   -DGGML_CUDA=ON        Enable CUDA backend  (NVIDIA GPU)
#   -DGGML_VULKAN=ON      Enable Vulkan backend (cross-platform GPU)
#   -DGGML_METAL=ON       Enable Metal backend  (Apple GPU)
#   -DGGML_OPENCL=ON      Enable OpenCL backend
#   -DGGML_SYCL=ON        Enable SYCL backend   (Intel GPU)
#   -DGGML_BLAS=ON        Enable BLAS backend
#   -DGGML_RPC=ON         Enable RPC backend
#   -DGGML_CCACHE=OFF     Disable ccache warning
#
# All GGML_* variables are automatically picked up by
# add_subdirectory(thirdparties/ggml) below.

set(GGML_BUILD ON CACHE BOOL "Build ggml")
set(GGML_SHARED OFF CACHE BOOL "Build ggml as shared library")

add_subdirectory(thirdparties/ggml)

# ---- Library ----

add_subdirectory(src)

# ---- Demo executable ----

add_executable(ggml-ann-demo
    src/main.cc
)

target_link_libraries(ggml-ann-demo PRIVATE
    ggml-ann-lib
)

# ---- Python bindings ----

option(GANN_BUILD_PYTHON "Build Python bindings via pybind11" ON)

if(GANN_BUILD_PYTHON)
    include(FetchContent)
    FetchContent_Declare(
      pybind11
      GIT_REPOSITORY https://github.com/pybind/pybind11.git
      GIT_TAG        v2.12.0
    )
    FetchContent_MakeAvailable(pybind11)
    
    add_subdirectory(python)
endif()

# ---- Tests ----

if(GANN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
