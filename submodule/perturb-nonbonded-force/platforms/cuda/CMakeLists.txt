# Adapted from the OpenMM example plugin
# (https://github.com/openmm/openmmexampleplugin), MIT License.
# Portions copyright (c) 2014-2021 Stanford University and the Authors.
# See THIRD_PARTY_NOTICES for the full MIT notice.
# Modifications copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT

# Both backends are linked into one plugin; dispatch is per force.
# CuPO owns its pair/mesh kernels. OMM retains the OpenMM CUDA/PME path.
set(PERTURB_CUDA_LIBRARY_NAME PerturbNonbondedForceCUDA)
set(SHARED_CUDA_TARGET ${PERTURB_CUDA_LIBRARY_NAME})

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
                HINTS "${CMAKE_INSTALL_PREFIX}/include" "${OPENMM_DIR}/include")
            find_library(CUPO_RUNTIME_LIBRARY NAMES cupo
                HINTS "${CMAKE_INSTALL_PREFIX}/lib" "${CMAKE_INSTALL_PREFIX}/lib64"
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
        "PerturbNonbondedPlugin strictly requires the CuPO runtime (Cupo::Runtime). "
        "Set -DCUPO_RUNTIME_DIR=<path> or -DCupoRuntime_DIR=<cmake-config-dir>.")
endif()

set(CUDA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(CUDA_SOURCE_CLASS CudaPerturbNonbondedKernelSources)
set(CUDA_KERNELS_CPP "${CMAKE_CURRENT_BINARY_DIR}/src/${CUDA_SOURCE_CLASS}.cpp")
set(CUDA_KERNELS_H "${CMAKE_CURRENT_BINARY_DIR}/src/${CUDA_SOURCE_CLASS}.h")
file(GLOB LEGACY_CUDA_KERNELS CONFIGURE_DEPENDS "${CUDA_SOURCE_DIR}/kernels/*.cu")
add_custom_command(OUTPUT "${CUDA_KERNELS_CPP}" "${CUDA_KERNELS_H}"
    COMMAND ${CMAKE_COMMAND}
        -D CUDA_SOURCE_DIR=${CUDA_SOURCE_DIR}
        -D CUDA_KERNELS_CPP=${CUDA_KERNELS_CPP}
        -D CUDA_KERNELS_H=${CUDA_KERNELS_H}
        -D CUDA_SOURCE_CLASS=${CUDA_SOURCE_CLASS}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/EncodeCUDAFiles.cmake"
    DEPENDS ${LEGACY_CUDA_KERNELS}
        "${CUDA_SOURCE_DIR}/${CUDA_SOURCE_CLASS}.cpp.in"
        "${CUDA_SOURCE_DIR}/${CUDA_SOURCE_CLASS}.h.in"
        "${CMAKE_CURRENT_SOURCE_DIR}/EncodeCUDAFiles.cmake")
set_source_files_properties("${CUDA_KERNELS_CPP}" "${CUDA_KERNELS_H}" PROPERTIES GENERATED TRUE)

set(_PERTURB_CUDA_SOURCES
    src/CudaPerturbNonbondedKernels.cpp
    "${CUDA_KERNELS_CPP}" "${CUDA_KERNELS_H}"
    src/CudaPerturbNonbondedKernelFactory.cpp
    src/CudaCupoPerturbNonbondedKernels.cpp
    src/CupoGraphExecutor.cpp
    src/CupoChargePreparer.cpp)

add_library(${SHARED_CUDA_TARGET} SHARED ${_PERTURB_CUDA_SOURCES})
target_include_directories(${SHARED_CUDA_TARGET} BEFORE PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/src")
target_compile_features(${SHARED_CUDA_TARGET} PRIVATE cxx_std_17)
target_compile_definitions(${SHARED_CUDA_TARGET} PRIVATE
    OPENMM_BUILDING_SHARED_LIBRARY
    PERTURB_ENABLE_CUPO)
target_link_libraries(${SHARED_CUDA_TARGET} PRIVATE
    ${SHARED_PERTURB_TARGET} OpenMM OpenMMCUDA
    Cupo::Runtime
    CUDA::cudart CUDA::cuda_driver)

set(_PERTURB_INSTALL_RPATH
    "${_PERTURB_ORIGIN};${_PERTURB_ORIGIN}/..;${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR};${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}/plugins;$<TARGET_FILE_DIR:Cupo::Runtime>;$<TARGET_FILE_DIR:CUDA::cudart>")

# Installed plugins find their sibling OpenMMCUDA, the API in ../, and the
# external runtime. Do not propagate link directories automatically: a
# toolkit-only build may link the CUDA driver stub, which must not be loaded.
set_target_properties(${SHARED_CUDA_TARGET} PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    BUILD_RPATH "${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR};${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}/plugins"
    INSTALL_RPATH "${_PERTURB_INSTALL_RPATH}"
    INSTALL_RPATH_USE_LINK_PATH FALSE)
if(APPLE)
    target_compile_options(${SHARED_CUDA_TARGET} PRIVATE -stdlib=libc++)
    target_link_options(${SHARED_CUDA_TARGET} PRIVATE -stdlib=libc++)
endif()
install(TARGETS ${SHARED_CUDA_TARGET}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/plugins
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}/plugins
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}/plugins)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
