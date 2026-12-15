# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

set(PERTURB_SWIG_WRAPPER "${CMAKE_CURRENT_BINARY_DIR}/PerturbNonbondedPluginWrapper.cpp")
set(PERTURB_PYTHON_PACKAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/PerturbNonbondedPlugin")
set(PERTURB_NONBONDED_PYTHON_INSTALL_DIR
    "${CMAKE_INSTALL_LIBDIR}/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages"
    CACHE PATH "Destination for the installed PerturbNonbonded Python package")

add_custom_command(
    OUTPUT "${PERTURB_SWIG_WRAPPER}" "${PERTURB_PYTHON_PACKAGE_DIR}/PerturbNonbondedPlugin.py"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${PERTURB_PYTHON_PACKAGE_DIR}"
    COMMAND "${SWIG_EXECUTABLE}" -python -c++
        -I"${OPENMM_INCLUDE_DIR}"
        -I"${CMAKE_SOURCE_DIR}/openmmapi/include"
        -outdir "${PERTURB_PYTHON_PACKAGE_DIR}"
        -o "${PERTURB_SWIG_WRAPPER}"
        "${CMAKE_CURRENT_SOURCE_DIR}/perturb_nonbonded_plugin.i"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/perturb_nonbonded_plugin.i"
        "${CMAKE_SOURCE_DIR}/openmmapi/include/PerturbNonbondedForce.h")

add_library(_PerturbNonbondedPlugin MODULE "${PERTURB_SWIG_WRAPPER}")
target_include_directories(_PerturbNonbondedPlugin PRIVATE
    "${CMAKE_SOURCE_DIR}/openmmapi/include"
    "${OPENMM_INCLUDE_DIR}")
target_link_libraries(_PerturbNonbondedPlugin PRIVATE
    ${SHARED_PERTURB_TARGET}
    OpenMM
    Python3::Module)
set_target_properties(_PerturbNonbondedPlugin PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${PERTURB_PYTHON_PACKAGE_DIR}"
    BUILD_RPATH "${CMAKE_BINARY_DIR};${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR};${OPENMM_DIR}/lib"
    INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR};${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR};${OPENMM_DIR}/lib")

add_custom_target(PythonInstall ALL
    COMMAND ${CMAKE_COMMAND} -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/PerturbNonbondedPlugin/__init__.py"
        "${PERTURB_PYTHON_PACKAGE_DIR}/__init__.py"
    COMMAND ${CMAKE_COMMAND} -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/PerturbNonbondedPlugin/testPluginInstallation.py"
        "${PERTURB_PYTHON_PACKAGE_DIR}/testPluginInstallation.py"
    DEPENDS _PerturbNonbondedPlugin)

install(TARGETS _PerturbNonbondedPlugin
    LIBRARY DESTINATION "${PERTURB_NONBONDED_PYTHON_INSTALL_DIR}/PerturbNonbondedPlugin")
install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/PerturbNonbondedPlugin/__init__.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/PerturbNonbondedPlugin/testPluginInstallation.py"
    "${PERTURB_PYTHON_PACKAGE_DIR}/PerturbNonbondedPlugin.py"
    DESTINATION "${PERTURB_NONBONDED_PYTHON_INSTALL_DIR}/PerturbNonbondedPlugin")

if(BUILD_TESTING AND TARGET PerturbNonbondedForceReference)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pytest"
        RESULT_VARIABLE _PERTURB_PYTEST_STATUS
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT _PERTURB_PYTEST_STATUS EQUAL 0)
        message(FATAL_ERROR
            "pytest is required in ${Python3_EXECUTABLE} when BUILD_TESTING=ON and "
            "NONBONDED_BUILD_PYTHON_WRAPPERS=ON. Install pytest or configure with -DBUILD_TESTING=OFF.")
    endif()
    set(_PERTURB_PYTEST_PYTHONPATH "${CMAKE_CURRENT_BINARY_DIR}")
    if(DEFINED ENV{PYTHONPATH} AND NOT "$ENV{PYTHONPATH}" STREQUAL "")
        set(_PERTURB_PYTEST_PYTHONPATH "${_PERTURB_PYTEST_PYTHONPATH}:$ENV{PYTHONPATH}")
    endif()

    set(_PERTURB_PYTEST_LD_DIRS "${CMAKE_BINARY_DIR}:${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}:${OPENMM_DIR}/${CMAKE_INSTALL_LIBDIR}/plugins")
    if(TARGET Cupo::Runtime)
        set(_PERTURB_PYTEST_LD_DIRS "${_PERTURB_PYTEST_LD_DIRS}:$<TARGET_FILE_DIR:Cupo::Runtime>")
    endif()
    if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
        set(_PERTURB_PYTEST_LD_DIRS "${_PERTURB_PYTEST_LD_DIRS}:$ENV{LD_LIBRARY_PATH}")
    endif()

    add_test(
        NAME TestPythonReferenceSchedules_Reference
        COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONPATH=${_PERTURB_PYTEST_PYTHONPATH}"
            "LD_LIBRARY_PATH=${_PERTURB_PYTEST_LD_DIRS}"
            "PYTHONSAFEPATH=1"
            "PERTURB_REFERENCE_PLUGIN_LIBRARY=$<TARGET_FILE:PerturbNonbondedForceReference>"
            "${Python3_EXECUTABLE}" -m pytest -v -m "not cuda"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_schedules.py"
    )
    set_tests_properties(TestPythonReferenceSchedules_Reference PROPERTIES
        LABELS "Reference;CPU;Python"
    )

    if(TARGET PerturbNonbondedForceCUDA)
        add_test(
            NAME TestPythonReferenceSchedules_CUDA
            COMMAND "${CMAKE_COMMAND}" -E env
                "PYTHONPATH=${_PERTURB_PYTEST_PYTHONPATH}"
                "LD_LIBRARY_PATH=${_PERTURB_PYTEST_LD_DIRS}"
                "PYTHONSAFEPATH=1"
                "PERTURB_REFERENCE_PLUGIN_LIBRARY=$<TARGET_FILE:PerturbNonbondedForceReference>"
                "PERTURB_CUDA_PLUGIN_LIBRARY=$<TARGET_FILE:PerturbNonbondedForceCUDA>"
                "${Python3_EXECUTABLE}" -m pytest -v -m "cuda"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_schedules.py"
        )
        set_tests_properties(TestPythonReferenceSchedules_CUDA PROPERTIES
            LABELS "CUDA;GPU;Python"
        )
    endif()
endif()
