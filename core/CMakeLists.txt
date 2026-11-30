cmake_minimum_required(VERSION 3.20)
project(amojump LANGUAGES CXX)

if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ZLIB REQUIRED)
find_package(BLAS REQUIRED)

find_package(Eigen3 CONFIG QUIET)
if(NOT Eigen3_FOUND)
    find_path(
        EIGEN3_INCLUDE_DIR
        Eigen/Dense
        PATH_SUFFIXES eigen3
        PATHS
            /opt/homebrew/include
            /opt/homebrew/opt/eigen/include
            /opt/homebrew/opt/eigen@3/include
            /usr/local/include
            /usr/local/opt/eigen/include
            /usr/local/opt/eigen@3/include
    )
    if(NOT EIGEN3_INCLUDE_DIR)
        message(FATAL_ERROR "Eigen3 not found. Install Eigen or set EIGEN3_INCLUDE_DIR.")
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(
        Eigen3::Eigen
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}"
    )
endif()

add_library(cnpy STATIC third_party/cnpy/cnpy.cpp)
target_include_directories(cnpy PUBLIC third_party/cnpy)
target_link_libraries(cnpy PUBLIC ZLIB::ZLIB)

add_executable(
    amojump
    src/main.cpp
    src/AmoEnum.cpp
    src/AmoEnum.h
    src/AmoJump.cpp
    src/AmoJump.h
    src/BICScorer.cpp
    src/BICScorer.h
    src/ChainComponents.cpp
    src/ChainComponents.h
    src/GrowShrinkTree.cpp
    src/GrowShrinkTree.h
    src/OrderBatchScorer.cpp
    src/OrderBatchScorer.h
    src/Scorer.h
    src/cpdag.cpp
    src/cpdag.h
    src/set_ops.cpp
    src/set_ops.h
    src/utils.h
)

target_include_directories(amojump PRIVATE src third_party)
if(BLAS_INCLUDE_DIRS)
    target_include_directories(amojump PRIVATE ${BLAS_INCLUDE_DIRS})
endif()
target_link_libraries(amojump PRIVATE cnpy Eigen3::Eigen ${BLAS_LIBRARIES})
target_compile_features(amojump PRIVATE cxx_std_23)

# Batch scorers (--batch_scorer omp | gpu); cpu needs nothing extra.
option(MEC_OPENMP "Build the OpenMP batch scorer (--batch_scorer omp)" ON)
option(MEC_GPU "Build the CUDA batch scorer in ../gpu (--batch_scorer gpu)" OFF)
if(MEC_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(amojump PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(amojump PRIVATE MEC_OPENMP=1)
        message(STATUS "OpenMP batch scorer: enabled")
    else()
        message(WARNING "OpenMP not found: --batch_scorer omp will be unavailable")
    endif()
endif()
if(MEC_GPU)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 6000 Ada; pass -DCMAKE_CUDA_ARCHITECTURES=... for another GPU
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # The .cu host pass may run a different compiler than the C++ sources (e.g. a conda gcc with its own sysroot
    # when the system glibc is newer than the CUDA headers support). The executable is linked by the C++ compiler,
    # so the CUDA host compiler's implicit link directories and libraries must not leak into that link.
    set(CMAKE_CUDA_IMPLICIT_LINK_LIBRARIES "")
    set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "${CUDAToolkit_LIBRARY_DIR}")
    set(CMAKE_CUDA_IMPLICIT_LINK_FRAMEWORK_DIRECTORIES "")
    target_sources(amojump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../gpu/gs_batch.cu ${CMAKE_CURRENT_SOURCE_DIR}/../gpu/gs_batch.h)
    set_target_properties(amojump PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY None
                                             CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")   # the runtime is CUDA::cudart below
    target_include_directories(amojump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../gpu)
    target_link_libraries(amojump PRIVATE CUDA::cudart)
    target_compile_definitions(amojump PRIVATE MEC_GPU=1)
    message(STATUS "CUDA batch scorer: enabled (arch ${CMAKE_CUDA_ARCHITECTURES})")
endif()
