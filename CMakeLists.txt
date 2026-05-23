cmake_minimum_required(VERSION 3.20)

project(my_llm_practice LANGUAGES CXX CUDA)

set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.6/bin/nvcc")
set(CMAKE_CUDA_ARCHITECTURES 75)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 默认Release
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
    set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS}  -O3")
else()
    # -G 开启CUDA kernel的device端调试符号（cuda-gdb用）
    # -lineinfo 在Release下保留行号信息（ncu用，不影响性能）
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g -O0")
    set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS}  -g -O0")
endif()

# 在 CMakeLists.txt 的 CUDA flags 里临时加上
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")

set(CUTLASS_PATH "$ENV{HOME}/cutlass/include")
set(CUTLASS_UTIL_PATH "$ENV{HOME}/cutlass/tools/util/include")

find_package(CUDAToolkit REQUIRED)

include_directories(
    include
    ${CUTLASS_PATH}
    ${CUTLASS_UTIL_PATH}
)

file(GLOB_RECURSE LIB_SOURCES
    src/*.cpp
    src/*.cc
    src/*.cu
    kernels/*.cu
)

add_library(my_llm_practice STATIC
    ${LIB_SOURCES}
)

target_link_libraries(my_llm_practice
    CUDA::cudart
    CUDA::cublas
)

# benchmark
file(GLOB BENCHMARK_SOURCES
    benchmark/*.cpp
    benchmark/*.cu
)

foreach(src ${BENCHMARK_SOURCES})
    # 提取文件名（去路径 + 去后缀）
    get_filename_component(name ${src} NAME_WE)

    # 生成可执行文件
    add_executable(${name} ${src})

    # 链接核心库
    target_link_libraries(${name}
        my_llm_practice
        CUDA::cudart
        CUDA::cublas
    )

    # CUDA separable compilation（避免 .cu 链接问题）
    set_target_properties(${name} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )
endforeach()

add_compile_definitions(PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
