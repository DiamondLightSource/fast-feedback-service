cmake_minimum_required(VERSION 3.28...3.30)
# Constraints on minimum version:
# - h5read: FindHDF5 only creates interface targets on 3.20+
# - dx2: declares 3.28 itself

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/cmake/Modules")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
# No C++20 module units. Scanning for them adds -fmodules-ts to every C++
# compile, which ccache cannot cache.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Set the CUDA compute capability target(s). Defaults to autodetecting
# the GPU in the build machine and building for that
include(SetCudaArchitectures)

project(fast-feedback-service LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS yes)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Static libraries here are linked into the nanobind Python modules, which
# are shared objects; CMake only implies -fPIC for SHARED and MODULE targets.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Precision for CUDA calculations. Double is the default because it is
# bit-exact against the CPU baseline; the reduced-precision (single) path
# is faster on FP64-throttled GPUs but drifts the pixel classification off
# the double result on ~1% of reflections (intensity impact stays within
# noise, but parity is lost). Opt into it deliberately.
option(USE_REDUCED_PRECISION "Use reduced (single) precision for CUDA calculations - faster but drifts pixel classification off the bit-exact double result" OFF)

include(SetDefaultBuildRelWithDebInfo)
include(AlwaysColourCompilation)
include(CheckCondaPins)

# Use ccache when it is installed. Set before the dependencies are fetched so
# their compiles are cached too.
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_CUDA_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
endif()

include_directories(include)

# Packages come from the active environment alone. The user package registry
# collects the build trees of other checkouts, which Eigen registers itself in.
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)

find_package(Python COMPONENTS Interpreter Development.Module NumPy REQUIRED)
include(PythonSitePackages)

# Where things install to. pip supplies these, pointing into the wheel it is
# assembling; a plain cmake build falls back to the prefix's own layout so that
# `cmake --install` still does something sensible.
if(SKBUILD)
    set(FFS_INSTALL_BINDIR ${SKBUILD_SCRIPTS_DIR})
    set(FFS_INSTALL_PYTHONDIR ${SKBUILD_PLATLIB_DIR}/ffs)
else()
    set(FFS_INSTALL_BINDIR bin)
    set(FFS_INSTALL_PYTHONDIR ${FFS_PYTHON_SITEARCH}/ffs)
endif()

# The version, and the small library that carries it into the programs
include(ResolveVersion)

# The service is built with CUDA. A machine without a working CUDA compiler
# falls back to the CPU baseline, its libraries and their tests, and nothing
# else. The test is for the compiler rather than the toolkit, because the GPU
# directories enable CUDA as a language; a toolkit found without nvcc would
# pass here and fail at project().
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(_ffs_cuda_compiler_found ON)
else()
    set(_ffs_cuda_compiler_found OFF)
endif()
option(FFS_ENABLE_CUDA
    "Build with CUDA; OFF builds the CPU baseline only, for machines without a CUDA compiler"
    ${_ffs_cuda_compiler_found})
unset(_ffs_cuda_compiler_found)

if(FFS_ENABLE_CUDA AND NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
        "FFS_ENABLE_CUDA is ON but no working CUDA compiler was found.\n"
        "   Put nvcc on PATH or set CUDACXX to it, or configure with\n"
        "   -DFFS_ENABLE_CUDA=OFF to build the CPU baseline only."
    )
endif()

if(FFS_ENABLE_CUDA)
    message(STATUS "Building CUDA components with ${CMAKE_CUDA_COMPILER}")

    # Imported targets are scoped to the directory that finds them, so
    # cuda_parser below needs CUDA::cudart found here at the root.
    find_package(CUDAToolkit REQUIRED)

    # SetCudaArchitectures already probed the local GPU; check that what
    # we are about to compile can actually run on it.
    if(FFS_DETECTED_GPU_ARCH)
        # A cubin loads on any later minor revision of its own major
        # generation but never across one (an sm_80 cubin runs on 8.6,
        # 8.7 and 8.9), and the driver can JIT PTX onto any device at or
        # above its virtual architecture. Warn only when neither route
        # covers the card that is actually here.
        set(GPU_IS_COVERED FALSE)
        math(EXPR DETECTED_MAJOR "${FFS_DETECTED_GPU_ARCH} / 10")
        foreach(arch IN LISTS FFS_CUDA_ARCH_REAL)
            math(EXPR ARCH_MAJOR "${arch} / 10")
            if(ARCH_MAJOR EQUAL DETECTED_MAJOR AND NOT arch GREATER FFS_DETECTED_GPU_ARCH)
                set(GPU_IS_COVERED TRUE)
            endif()
        endforeach()
        foreach(arch IN LISTS FFS_CUDA_ARCH_VIRTUAL)
            if(NOT arch GREATER FFS_DETECTED_GPU_ARCH)
                set(GPU_IS_COVERED TRUE)
            endif()
        endforeach()

        if(GPU_IS_COVERED)
            message(STATUS "✓ Compiled architectures cover the detected GPU")
        else()
            message(WARNING
                "Nothing being compiled can run on the GPU in this machine (sm_${FFS_DETECTED_GPU_ARCH}).\n"
                "   Building for: ${CMAKE_CUDA_ARCHITECTURES}\n"
                "   The resulting binaries will fail to load here.\n"
                "   To build for the detected GPU: cmake -DCUDA_ARCH=native ..\n"
                "   To build what the container ships: cmake -DCUDA_ARCH=all-supported .."
            )
        endif()
    else()
        message(STATUS "Could not detect GPU compute capability (nvidia-smi not available or no GPU present)")
    endif()
elseif(CMAKE_CUDA_COMPILER)
    message(STATUS "FFS_ENABLE_CUDA is OFF: building the CPU baseline only")
else()
    message(WARNING
        "No working CUDA compiler found: building the CPU baseline only, without\n"
        "   the spotfinder, integrator or fast indexer. Put nvcc on PATH and\n"
        "   reconfigure with -DFFS_ENABLE_CUDA=ON for the full build."
    )
endif()

# Dependency fetching
# Find packages that are in conda environment
# No versions: the conda pins choose them, and these version files reject a
# request from an older major, so a minimum here breaks at each new major
find_package(fmt REQUIRED)
find_package(spdlog REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(mdspan REQUIRED)

# Dependencies taken from git, or from the environment when it has them
include(Dependencies)
FetchContent_MakeAvailable(nanobind argparse lodepng)

# lodepng ships no cmake build of its own
add_library(lodepng STATIC "${lodepng_SOURCE_DIR}/lodepng.cpp")
target_include_directories(lodepng PUBLIC "${lodepng_SOURCE_DIR}")

# ffbidx is a CUDA project throughout, so a CPU baseline build leaves it out.
if(FFS_ENABLE_CUDA)
    # Required for Python module build of ffbidx
    set(BUILD_FAST_INDEXER ON CACHE BOOL "" FORCE)
    set(PYTHON_MODULE ON CACHE BOOL "" FORCE)
    set(PYTHON_MODULE_RPATH ON CACHE BOOL "" FORCE)

    # ffbidx installs its own python module here, and the module's runtime path
    # expects its library one directory tree up. Under a wheel build that is the
    # site-packages being assembled; a plain cmake build gets the prefix-relative
    # path instead, so the destination stays inside whatever prefix it is given.
    if(SKBUILD)
        set(PYTHON_MODULE_PATH ${SKBUILD_PLATLIB_DIR} CACHE PATH "ffbidx python site-packages path" FORCE)
    else()
        set(PYTHON_MODULE_PATH ${FFS_PYTHON_SITEARCH} CACHE PATH "ffbidx python site-packages path" FORCE)
    endif()

    FetchContent_MakeAvailable(ffbidx)
endif()

FetchContent_MakeAvailable(GTest)

# Discover GoogleTest cases at ctest time, not build time. The default
# POST_BUILD mode runs each test binary during the build, where conda's
# rpath makes it load the stale installed libdx2.so and fail on any dx2
# ABI change. gtest_discover_tests() reads this default, so it also
# covers the dx2 submodule without editing it. Must be set before
# add_subdirectory(dx2).
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

# Handle inclusion of dx2 dependency using git submodule
set(dx2_SOURCE_DIR "${CMAKE_SOURCE_DIR}/dx2")

if(EXISTS ${dx2_SOURCE_DIR}/CMakeLists.txt)
    # dx2 declares its library without a type and, as a subproject, follows
    # BUILD_SHARED_LIBS here. That is left unset, so dx2 is static: it is
    # absorbed into the binaries and the extension modules, which leaves the
    # wheel carrying no shared library of its own and nothing to resolve at
    # runtime.

    # dx2 compiles bitshuffle into itself, and bitshuffle picks its SIMD
    # kernels from the compiler's predefined macros: without a flag an
    # x86-64 build gets SSE2 only. AVX2 is the floor for every x86-64 host
    # the service runs on. aarch64 has NEON on by default and rejects the
    # flag, so it is left empty there.
    if(NOT DEFINED DX2_BITSHUFFLE_SIMD_FLAGS)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
            set(DX2_BITSHUFFLE_SIMD_FLAGS "-mavx2" CACHE STRING
                "Extra compile flags for the bitshuffle core built into dx2")
        endif()
    endif()

    # dx2 builds its tests only when it is the top-level project. They
    # run here as well because this build differs from the one dx2 tests
    # itself: static, with AVX2 bitshuffle kernels and this environment's
    # HDF5 and LZ4.
    set(DX2_BUILD_TESTS ON)

    add_subdirectory(${dx2_SOURCE_DIR})
    message(STATUS "Found dx2: ${dx2_SOURCE_DIR}")
else()
    message(FATAL_ERROR "dx2 submodule not found. Please run 'git submodule update --init --recursive'.")
endif()



# Create an interface library for compile definitions
add_library(compile_options INTERFACE)

# Eigen's device std::complex helpers need constexpr as __host__ __device__ (#20015).
target_compile_options(compile_options INTERFACE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
)

# Add compile definitions if enabled
if(USE_REDUCED_PRECISION)
    target_compile_definitions(compile_options INTERFACE USE_REDUCED_PRECISION)
    message(STATUS "Building with reduced (single) precision")
else()
    message(STATUS "Building with double precision")
endif()

# Make a common C++ library for shared code
add_library(ffs_common STATIC
    src/ffs/ffs_logger.cc
    src/ffs/thread_count.cc
)
target_include_directories(ffs_common PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(ffs_common PUBLIC
    compile_options
    spdlog::spdlog
    fmt::fmt
)

# Reading images and their metadata through dx2, shared by the GPU programs
add_library(ffs_image STATIC
    src/ffs/cbf_image_source.cc
    src/ffs/frame_reader.cc
    src/ffs/image_metadata.cc
    src/ffs/shm_image_source.cc
)
target_link_libraries(ffs_image
    PUBLIC ffs_common dx2
    PRIVATE nlohmann_json::nlohmann_json
)

# Argument parsing and the startup banner, shared by the programs only
add_library(ffs_cli STATIC
    src/ffs/arg_parser.cc
    src/ffs/banner.cc
)
# Links the version, which ffs_common must not, so tests do not relink per commit
target_link_libraries(ffs_cli
    PUBLIC argparse
    PRIVATE ffs_version fmt::fmt compile_options
)

# The banner on its own, which the modulefile runs on load
add_executable(ffs_banner src/ffs/ffs_banner.cc)
target_link_libraries(ffs_banner PRIVATE ffs_cli ffs_version argparse)
install(TARGETS ffs_banner RUNTIME DESTINATION ${FFS_INSTALL_BINDIR} COMPONENT ffs)

# Conditionally add a CUDA common library
if (FFS_ENABLE_CUDA)
    add_library(cuda_parser STATIC
        src/ffs/cuda_arg_parser.cc
    )

    target_include_directories(cuda_parser PUBLIC
        ${CMAKE_SOURCE_DIR}/include
    )

    target_link_libraries(cuda_parser
        ffs_cli
        argparse
        CUDA::cudart
    )
endif()

enable_testing()

add_subdirectory(h5read)
add_subdirectory(baseline)
if(FFS_ENABLE_CUDA)
    add_subdirectory(spotfinder)
    add_subdirectory(integrator)
endif()
