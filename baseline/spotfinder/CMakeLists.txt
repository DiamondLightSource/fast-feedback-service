cmake_minimum_required(VERSION 3.19)

project(baseline)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/../../cmake/Modules")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_C_STANDARD 99)

include(SetDefaultBuildRelWithDebInfo)
include(AlwaysColourCompilation)

include_directories(../../include)

if (NOT TARGET fmt::fmt)
    set(FETCHCONTENT_QUIET OFF)
    include(FetchContent)
    FetchContent_Declare(
        fmt
        GIT_REPOSITORY https://github.com/fmtlib/fmt.git
        GIT_TAG        11.0.2
        FIND_PACKAGE_ARGS
    )
    FetchContent_MakeAvailable(fmt)
endif()


# Static so the spotfinder binaries absorb it and nothing has to be
# installed alongside them or resolved at runtime.
add_library(standalone STATIC standalone.cc )
target_include_directories(standalone PUBLIC .)
