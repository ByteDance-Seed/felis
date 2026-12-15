# Adapted from the OpenMM example plugin
# (https://github.com/openmm/openmmexampleplugin), MIT License.
# Portions copyright (c) 2014-2021 Stanford University and the Authors.
# See THIRD_PARTY_NOTICES for the full MIT notice.
# SPDX-License-Identifier: MIT

FILE(GLOB CUDA_KERNELS "${CUDA_SOURCE_DIR}/kernels/*.cu")
SET(CUDA_FILE_DECLARATIONS "")
SET(CUDA_FILE_DEFINITIONS "")
FOREACH(file ${CUDA_KERNELS})
    # Treat kernel source as a string, not a CMake list.  Escape it for a C++
    # string literal while preserving semicolons (FILE READ normalizes CRLF).
    FILE(READ "${file}" file_content)
    STRING(REPLACE "\\" "\\\\" file_content "${file_content}")
    STRING(REPLACE "\"" "\\\"" file_content "${file_content}")
    STRING(REPLACE "\r" "\\r" file_content "${file_content}")
    STRING(REPLACE "\n" "\\n\"\n\"" file_content "${file_content}")

    GET_FILENAME_COMPONENT(variable_name "${file}" NAME_WE)
    STRING(APPEND CUDA_FILE_DECLARATIONS "    static const std::string ${variable_name};\n")
    STRING(APPEND CUDA_FILE_DEFINITIONS
        "const string ${CUDA_SOURCE_CLASS}::${variable_name} = \"${file_content}\";\n")
ENDFOREACH()

# Generate complete files in one pass: never append to a previously generated
# output, and leave timestamps untouched when the contents have not changed.
CONFIGURE_FILE("${CUDA_SOURCE_DIR}/${CUDA_SOURCE_CLASS}.cpp.in" "${CUDA_KERNELS_CPP}" @ONLY)
CONFIGURE_FILE("${CUDA_SOURCE_DIR}/${CUDA_SOURCE_CLASS}.h.in" "${CUDA_KERNELS_H}" @ONLY)
