cmake_minimum_required(VERSION 3.16)
project(xpbd_bone_physics LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(XPBD_ENABLE_LTCG "Enable MSVC Whole Program Optimization (/GL /LTCG)" ON)
set(XPBD_PGO_MODE "NONE" CACHE STRING "MSVC PGO mode: NONE, GEN, USE")
set(XPBD_PGO_DB "" CACHE FILEPATH "Path to .pgd file for MSVC PGO")

set(XPBD_CORE_COMMON
    src/core/xpbd_cpu_detect.cpp
    src/core/xpbd_graph_color.cpp
    src/core/xpbd_broadphase.cpp
    src/core/xpbd_solver.cpp
    src/core/xpbd_fbik.cpp
    src/core/xpbd_anim_physics.cpp
    src/core/xpbd_cloth_solver.cpp
    src/core/xpbd_cloth_remesh.cpp
    src/core/xpbd_global_world.cpp
    src/core/xpbd_kernel_scalar.cpp
    src/core/xpbd_kernel_sse42.cpp
    src/core/xpbd_kernel_avx2.cpp
    src/core/xpbd_kernel_avx512.cpp
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    set(XPBD_IS_X86 TRUE)
else()
    set(XPBD_IS_X86 FALSE)
endif()

if(XPBD_IS_X86)
    set_source_files_properties(src/core/xpbd_kernel_sse42.cpp PROPERTIES
        COMPILE_DEFINITIONS "XPBD_COMPILE_SSE42"
    )
    set_source_files_properties(src/core/xpbd_kernel_avx2.cpp PROPERTIES
        COMPILE_DEFINITIONS "XPBD_COMPILE_AVX2"
    )
    set_source_files_properties(src/core/xpbd_kernel_avx512.cpp PROPERTIES
        COMPILE_DEFINITIONS "XPBD_COMPILE_AVX512"
    )
    if(MSVC)
        set_source_files_properties(src/core/xpbd_kernel_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
        )
        set_source_files_properties(src/core/xpbd_kernel_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512"
        )
    else()
        set_source_files_properties(src/core/xpbd_kernel_sse42.cpp PROPERTIES
            COMPILE_OPTIONS "-msse4.2"
        )
        set_source_files_properties(src/core/xpbd_kernel_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma"
        )
        set_source_files_properties(src/core/xpbd_kernel_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512bw;-mavx512vl;-mfma"
        )
    endif()
endif()

add_library(xpbd_core STATIC ${XPBD_CORE_COMMON})
target_include_directories(xpbd_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
)

# Shared library exposing flat C-ABI for Blender Python ctypes / CFFI / pybind11
add_library(xpbd_bone_capi SHARED
    src/capi/xpbd_capi.cpp
)
target_link_libraries(xpbd_bone_capi PRIVATE xpbd_core)
target_include_directories(xpbd_bone_capi PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/capi
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
)
target_compile_definitions(xpbd_bone_capi PRIVATE XPBD_CAPI_EXPORTS)
set_target_properties(xpbd_bone_capi PROPERTIES
    OUTPUT_NAME "xpbd_bone_capi"
    PREFIX "${CMAKE_SHARED_LIBRARY_PREFIX}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(WIN32)
    set_target_properties(xpbd_bone_capi PROPERTIES
        PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/bin"
    )
endif()

# Standalone pure-C++ test & SIMD benchmark executable
add_executable(xpbd_tests tests/xpbd_tests.cpp)
target_link_libraries(xpbd_tests PRIVATE xpbd_core)

if(MSVC)
    target_compile_definitions(xpbd_core PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(xpbd_bone_capi PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(xpbd_tests PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)

    # Note: Keep /fp:precise on xpbd_tests.cpp so std::isfinite checks remain reliable.
    set(XPBD_MSVC_OPT_FLAGS /O2 /Oi /Ot /Ob3 /fp:fast /Qfast_transcendentals /Gw /EHsc /W3 /wd4244 /wd4267)
    set(XPBD_MSVC_TEST_FLAGS /O2 /Oi /Ot /Ob3 /fp:precise /Gw /EHsc /W3 /wd4244 /wd4267)
    if(XPBD_ENABLE_LTCG OR NOT XPBD_PGO_MODE STREQUAL "NONE")
        list(APPEND XPBD_MSVC_OPT_FLAGS /GL)
        list(APPEND XPBD_MSVC_TEST_FLAGS /GL)
        set_target_properties(xpbd_core PROPERTIES STATIC_LIBRARY_OPTIONS "/LTCG")
    endif()

    target_compile_options(xpbd_core PRIVATE $<$<CONFIG:Release>:${XPBD_MSVC_OPT_FLAGS}>)
    target_compile_options(xpbd_bone_capi PRIVATE $<$<CONFIG:Release>:${XPBD_MSVC_OPT_FLAGS}>)
    target_compile_options(xpbd_tests PRIVATE $<$<CONFIG:Release>:${XPBD_MSVC_TEST_FLAGS}>)

    set(XPBD_CAPI_LINK_FLAGS /OPT:REF /OPT:ICF)
    set(XPBD_TEST_LINK_FLAGS /OPT:REF /OPT:ICF)
    if(XPBD_PGO_MODE STREQUAL "GEN")
        if(NOT XPBD_PGO_DB)
            set(XPBD_PGO_DB "${CMAKE_CURRENT_BINARY_DIR}/xpbd_bone_capi.pgd")
        endif()
        list(APPEND XPBD_CAPI_LINK_FLAGS "/LTCG:PGI" "/PGD:${XPBD_PGO_DB}")
        list(APPEND XPBD_TEST_LINK_FLAGS /LTCG)
    elseif(XPBD_PGO_MODE STREQUAL "USE")
        if(NOT XPBD_PGO_DB)
            set(XPBD_PGO_DB "${CMAKE_CURRENT_BINARY_DIR}/xpbd_bone_capi.pgd")
        endif()
        list(APPEND XPBD_CAPI_LINK_FLAGS "/LTCG:PGO" "/PGD:${XPBD_PGO_DB}")
        list(APPEND XPBD_TEST_LINK_FLAGS /LTCG)
    elseif(XPBD_ENABLE_LTCG)
        list(APPEND XPBD_CAPI_LINK_FLAGS /LTCG)
        list(APPEND XPBD_TEST_LINK_FLAGS /LTCG)
    endif()

    target_link_options(xpbd_bone_capi PRIVATE $<$<CONFIG:Release>:${XPBD_CAPI_LINK_FLAGS}>)
    target_link_options(xpbd_tests PRIVATE $<$<CONFIG:Release>:${XPBD_TEST_LINK_FLAGS}>)
else()
    target_compile_options(xpbd_core PRIVATE -O3 -ffast-math -fno-finite-math-only -Wall -Wextra)
    target_compile_options(xpbd_bone_capi PRIVATE -O3 -ffast-math -fno-finite-math-only -Wall -Wextra)
    target_compile_options(xpbd_tests PRIVATE -O3 -Wall -Wextra)
endif()
