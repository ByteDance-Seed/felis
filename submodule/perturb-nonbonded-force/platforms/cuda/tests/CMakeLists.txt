# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

# Public-behavior tests for explicit CuPO selection and dual-backend dispatch.
if(NONBONDED_ENABLE_CUPO)
    add_executable(TestCudaBackendSelection TestCudaBackendSelection.cpp)
    target_link_libraries(TestCudaBackendSelection PRIVATE
        ${SHARED_CUDA_TARGET} ${SHARED_PERTURB_TARGET} OpenMM OpenMMCUDA)
    foreach(precision single mixed)
        add_test(NAME TestCudaBackendSelection_${precision} COMMAND TestCudaBackendSelection ${precision})
        set_tests_properties(TestCudaBackendSelection_${precision} PROPERTIES
            LABELS "CUDA;backend" ENVIRONMENT "PERTURB_CUPO_SPLITTING=ewald")
    endforeach()
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/TestCupoPerturbModel.cpp")
    add_executable(TestCupoPerturbModel TestCupoPerturbModel.cpp)
    target_include_directories(TestCupoPerturbModel PRIVATE
        "${PROJECT_SOURCE_DIR}/platforms/cuda/include")
    add_test(NAME TestCupoPerturbModel COMMAND TestCupoPerturbModel)
    set_tests_properties(TestCupoPerturbModel PROPERTIES LABELS "CuPO;host")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/TestCupoPerturbExpression.cpp")
    add_executable(TestCupoPerturbExpression TestCupoPerturbExpression.cpp)
    target_include_directories(TestCupoPerturbExpression PRIVATE
        "${PROJECT_SOURCE_DIR}/platforms/cuda/include")
    target_link_libraries(TestCupoPerturbExpression PRIVATE OpenMM)
    add_test(NAME TestCupoPerturbExpression COMMAND TestCupoPerturbExpression)
    set_tests_properties(TestCupoPerturbExpression PROPERTIES LABELS "CuPO;host")
endif()

include_directories(BEFORE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
include_directories("${CMAKE_SOURCE_DIR}/openmmapi/include")
include_directories("${CMAKE_SOURCE_DIR}/serialization/include")
include_directories("${CMAKE_SOURCE_DIR}/platforms/reference/include")
include_directories("${CMAKE_SOURCE_DIR}/platforms/reference/src")
include_directories("${CMAKE_SOURCE_DIR}/platforms/cuda/include")
include_directories("${CMAKE_SOURCE_DIR}/platforms/cuda/src")
include_directories("${CMAKE_SOURCE_DIR}/tests")

# Preserve OMM CUDA particle/PME-query regressions as well as CuPO tests.
add_executable(TestCudaPerturbNonbondedForce TestCudaPerturbNonbondedForce.cpp
    "${PROJECT_SOURCE_DIR}/platforms/reference/src/ReferencePerturbNonbondedKernels.cpp"
    "${PROJECT_SOURCE_DIR}/platforms/reference/src/ReferencePerturbNonbondedKernelFactory.cpp"
    "${PROJECT_SOURCE_DIR}/platforms/reference/src/ReferencePerturbLJCoulombIxn.cpp")
target_link_libraries(TestCudaPerturbNonbondedForce PRIVATE
    ${SHARED_CUDA_TARGET} ${SHARED_PERTURB_TARGET} OpenMM OpenMMCUDA
    CUDA::cuda_driver CUDA::cudart)
foreach(precision single mixed double)
    add_test(NAME TestCudaPerturbNonbondedForce_${precision}
        COMMAND TestCudaPerturbNonbondedForce ${precision})
    set_tests_properties(TestCudaPerturbNonbondedForce_${precision} PROPERTIES LABELS "CUDA;OMM;queries")
endforeach()

if(NONBONDED_ENABLE_CUPO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/TestCudaCupoPerturbNonbondedForce.cpp")
    add_executable(TestCudaCupoPerturbNonbondedForce
        TestCudaCupoPerturbNonbondedForce.cpp)
    target_include_directories(TestCudaCupoPerturbNonbondedForce PRIVATE
        "${PROJECT_SOURCE_DIR}/tests"
        "${PROJECT_SOURCE_DIR}/platforms/cuda/include")
    target_link_libraries(TestCudaCupoPerturbNonbondedForce PRIVATE
        ${SHARED_CUDA_TARGET} ${SHARED_PERTURB_TARGET}
        OpenMM OpenMMCUDA CUDA::cudart CUDA::cuda_driver)
    foreach(precision single mixed)
        add_test(NAME TestCudaCupoPerturbNonbondedForce_${precision}
            COMMAND TestCudaCupoPerturbNonbondedForce ${precision})
        set_tests_properties(TestCudaCupoPerturbNonbondedForce_${precision}
            PROPERTIES LABELS "CUDA;CuPO" ENVIRONMENT "PERTURB_CUPO_SPLITTING=ewald")
    endforeach()
endif()
