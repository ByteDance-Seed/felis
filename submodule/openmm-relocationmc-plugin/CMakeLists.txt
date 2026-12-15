# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

cmake_minimum_required(VERSION 3.18)
project(OpenMMRelocationMCPlugin VERSION 0.2.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)

set(OPENMM_DIR "/usr/local/openmm" CACHE PATH "OpenMM installation prefix")
set(PERTURB_NONBONDED_INSTALL_DIR "${OPENMM_DIR}" CACHE PATH
    "Prefix containing a pre-installed PerturbNonbondedPlugin")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_path(OPENMM_INCLUDE_DIR openmm/Context.h
    HINTS "${OPENMM_DIR}/include"
    REQUIRED)
find_library(OPENMM_LIBRARY OpenMM
    HINTS "${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}" "${OPENMM_DIR}/lib"
    REQUIRED)
add_library(OpenMM::OpenMM UNKNOWN IMPORTED)
set_target_properties(OpenMM::OpenMM PROPERTIES
    IMPORTED_LOCATION "${OPENMM_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${OPENMM_INCLUDE_DIR}")
set(RELOCATIONMC_OPENMM_TARGET OpenMM::OpenMM)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${OPENMM_DIR}" CACHE PATH "Installation prefix" FORCE)
endif()

file(GLOB RELOCATIONMC_API_HEADERS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include/internal/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/serialization/include/*.h")
file(GLOB RELOCATIONMC_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/src/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/serialization/src/*.cpp")

set(RELOCATIONMC_LIBRARY_NAME RelocationMCPlugin)
set(SHARED_RELOCATIONMC_TARGET ${RELOCATIONMC_LIBRARY_NAME})
add_library(${SHARED_RELOCATIONMC_TARGET} SHARED ${RELOCATIONMC_SOURCES} ${RELOCATIONMC_API_HEADERS})
target_compile_definitions(${SHARED_RELOCATIONMC_TARGET} PRIVATE RELOCATIONMC_BUILDING_SHARED_LIBRARY)
target_include_directories(${SHARED_RELOCATIONMC_TARGET}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/openmmapi/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/serialization/include")
target_link_libraries(${SHARED_RELOCATIONMC_TARGET} PUBLIC ${RELOCATIONMC_OPENMM_TARGET})
set_target_properties(${SHARED_RELOCATIONMC_TARGET} PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    INSTALL_RPATH "$ORIGIN")

install(TARGETS ${SHARED_RELOCATIONMC_TARGET}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY openmmapi/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")
install(DIRECTORY serialization/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")

if(BUILD_TESTING)
    add_subdirectory(serialization/tests)
    add_subdirectory(tests)
endif()

option(RELOCATIONMC_BUILD_CUDA_LIB "Build the CUDA implementation (required)" ON)
if(NOT RELOCATIONMC_BUILD_CUDA_LIB)
    message(FATAL_ERROR
        "RelocationMCPlugin strictly requires CUDA (RELOCATIONMC_BUILD_CUDA_LIB=ON) "
        "with CUDA Toolkit >= 13.4 and a CuPO-enabled PerturbNonbondedPlugin.")
endif()

find_package(CUDAToolkit 13.4 REQUIRED)
find_path(OPENMM_CUDA_INCLUDE_DIR openmm/cuda/CudaKernelSources.h
    HINTS "${OPENMM_DIR}/include"
    REQUIRED)
set(PERTURB_NONBONDED_HEADER "${PERTURB_NONBONDED_INSTALL_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/PerturbNonbondedForce.h")
set(PERTURB_NONBONDED_INTERNAL_HEADER "${PERTURB_NONBONDED_INSTALL_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/internal/PerturbNonbondedForceImpl.h")
set(PERTURB_NONBONDED_BUILD_CONFIG_HEADER "${PERTURB_NONBONDED_INSTALL_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/internal/PerturbNonbondedBuildConfig.h")
set(PERTURB_NONBONDED_CORE_LIBRARY "${PERTURB_NONBONDED_INSTALL_DIR}/${CMAKE_INSTALL_LIBDIR}/libPerturbNonbondedPlugin${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(PERTURB_NONBONDED_CUDA_LIBRARY "${PERTURB_NONBONDED_INSTALL_DIR}/${CMAKE_INSTALL_LIBDIR}/plugins/libPerturbNonbondedForceCUDA${CMAKE_SHARED_LIBRARY_SUFFIX}")
foreach(required_file
        "${PERTURB_NONBONDED_HEADER}"
        "${PERTURB_NONBONDED_INTERNAL_HEADER}"
        "${PERTURB_NONBONDED_BUILD_CONFIG_HEADER}"
        "${PERTURB_NONBONDED_CORE_LIBRARY}"
        "${PERTURB_NONBONDED_CUDA_LIBRARY}")
    if(NOT EXISTS "${required_file}")
        message(FATAL_ERROR
            "RelocationMC strictly requires a pre-installed CuPO-enabled PerturbNonbondedPlugin. "
            "Missing: ${required_file}. Install PerturbNonbondedPlugin first or set "
            "PERTURB_NONBONDED_INSTALL_DIR to its installation prefix.")
    endif()
endforeach()
file(READ "${PERTURB_NONBONDED_BUILD_CONFIG_HEADER}" _PERTURB_BUILD_CONFIG_CONTENTS)
if(NOT _PERTURB_BUILD_CONFIG_CONTENTS MATCHES "PERTURB_NONBONDED_CUPO_ENABLED[ \t]+1")
    message(FATAL_ERROR
        "RelocationMC strictly requires PerturbNonbondedPlugin built with CuPO enabled "
        "(PERTURB_NONBONDED_CUPO_ENABLED 1 not found in ${PERTURB_NONBONDED_BUILD_CONFIG_HEADER}).")
endif()

set(CUPO_RUNTIME_DIR "$ENV{CUPO_RUNTIME_DIR}" CACHE PATH
    "CuPO installation/source root (include/ and lib/ or build/), or its build directory")
if(NOT TARGET Cupo::Runtime)
    if(CupoRuntime_DIR)
        find_package(CupoRuntime REQUIRED CONFIG)
    elseif(CUPO_RUNTIME_DIR)
        find_path(CUPO_RUNTIME_INCLUDE_DIR cupo/dspace.h
            PATHS "${CUPO_RUNTIME_DIR}/include" "${CUPO_RUNTIME_DIR}/../include"
            NO_DEFAULT_PATH REQUIRED)
        find_library(CUPO_RUNTIME_LIBRARY NAMES cupo
            PATHS "${CUPO_RUNTIME_DIR}/lib" "${CUPO_RUNTIME_DIR}/lib64"
                  "${CUPO_RUNTIME_DIR}/build" "${CUPO_RUNTIME_DIR}"
            NO_DEFAULT_PATH REQUIRED)
        add_library(Cupo::Runtime SHARED IMPORTED)
        set_target_properties(Cupo::Runtime PROPERTIES
            IMPORTED_LOCATION "${CUPO_RUNTIME_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${CUPO_RUNTIME_INCLUDE_DIR}")
    else()
        find_package(CupoRuntime QUIET CONFIG)
        if(NOT TARGET Cupo::Runtime)
            find_path(CUPO_RUNTIME_INCLUDE_DIR cupo/dspace.h
                HINTS "${PERTURB_NONBONDED_INSTALL_DIR}/include" "${CMAKE_INSTALL_PREFIX}/include" "${OPENMM_DIR}/include")
            find_library(CUPO_RUNTIME_LIBRARY NAMES cupo
                HINTS "${PERTURB_NONBONDED_INSTALL_DIR}/lib" "${PERTURB_NONBONDED_INSTALL_DIR}/lib64"
                      "${CMAKE_INSTALL_PREFIX}/lib" "${CMAKE_INSTALL_PREFIX}/lib64"
                      "${OPENMM_DIR}/lib" "${OPENMM_DIR}/lib64")
            if(CUPO_RUNTIME_INCLUDE_DIR AND CUPO_RUNTIME_LIBRARY)
                add_library(Cupo::Runtime SHARED IMPORTED)
                set_target_properties(Cupo::Runtime PROPERTIES
                    IMPORTED_LOCATION "${CUPO_RUNTIME_LIBRARY}"
                    INTERFACE_INCLUDE_DIRECTORIES "${CUPO_RUNTIME_INCLUDE_DIR}")
            endif()
        endif()
    endif()
endif()
if(NOT TARGET Cupo::Runtime)
    message(FATAL_ERROR
        "RelocationMCPlugin strictly requires the CuPO runtime (Cupo::Runtime). "
        "Set -DCUPO_RUNTIME_DIR=<path> or -DCupoRuntime_DIR=<cmake-config-dir>.")
endif()

find_library(OPENMM_CUDA_LIBRARY OpenMMCUDA
    HINTS "${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}/plugins" "${OPENMM_DIR}/lib/plugins"
    REQUIRED)
add_subdirectory(platforms/cuda)

option(BUILD_PYTHON_WRAPPERS "Build the Python API" ON)
if(BUILD_PYTHON_WRAPPERS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
    find_program(SWIG_EXECUTABLE swig REQUIRED)
    add_subdirectory(python)
endif()
