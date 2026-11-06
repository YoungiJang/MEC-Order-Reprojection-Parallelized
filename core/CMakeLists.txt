cmake_minimum_required(VERSION 3.20)
project(mec_order_reprojection LANGUAGES CXX)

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

# The executable keeps the name `boss`: every pipeline command and script invokes it by that name.
add_executable(
    boss
    src/main.cpp
    src/BICScorer.cpp
    src/BICScorer.h
    src/BossOrderSearch.cpp
    src/BossOrderSearch.h
    src/AmoEnum.cpp
    src/AmoEnum.h
    src/AmoJump.cpp
    src/AmoJump.h
    src/ChainComponents.cpp
    src/ChainComponents.h
    src/cpdag.cpp
    src/cpdag.h
    src/ScorerInterface.h
    src/set_ops.cpp
    src/set_ops.h
    src/utils.h
)

target_include_directories(boss PRIVATE src third_party)
if(BLAS_INCLUDE_DIRS)
    target_include_directories(boss PRIVATE ${BLAS_INCLUDE_DIRS})
endif()
target_link_libraries(boss PRIVATE cnpy Eigen3::Eigen ${BLAS_LIBRARIES})
target_compile_features(boss PRIVATE cxx_std_23)
