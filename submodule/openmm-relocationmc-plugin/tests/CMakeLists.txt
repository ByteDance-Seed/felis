# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

ADD_EXECUTABLE(TestRelocationMC TestRelocationMC.cpp)
TARGET_INCLUDE_DIRECTORIES(TestRelocationMC PRIVATE ${CMAKE_SOURCE_DIR}/platforms/cuda/include)
TARGET_LINK_LIBRARIES(TestRelocationMC PRIVATE RelocationMCPlugin ${RELOCATIONMC_OPENMM_TARGET})
ADD_TEST(NAME TestRelocationMC COMMAND TestRelocationMC)

ADD_EXECUTABLE(TestMTMAugmentedPool TestMTMAugmentedPool.cpp)
ADD_TEST(NAME TestMTMAugmentedPool COMMAND TestMTMAugmentedPool)

FIND_PACKAGE(Python3 COMPONENTS Interpreter QUIET)
IF(Python3_Interpreter_FOUND)
    ADD_TEST(NAME TestEncodeCUDAFiles
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/TestEncodeCUDAFiles.py"
            --cmake "${CMAKE_COMMAND}" --cxx "${CMAKE_CXX_COMPILER}")
ENDIF()
