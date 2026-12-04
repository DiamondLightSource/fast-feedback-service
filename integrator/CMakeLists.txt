project(integrator CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(LZ4 REQUIRED)
find_package(Bitshuffle REQUIRED)

add_executable(integrator
    integrator.cc
    integrator.cu
    kabsch.cu
    background.cu
    ${CMAKE_SOURCE_DIR}/src/integrator/extent.cc
    ${CMAKE_SOURCE_DIR}/src/integrator/lp_correction.cc
    ${CMAKE_SOURCE_DIR}/src/integrator/coordinate_system.cc
    ${CMAKE_SOURCE_DIR}/src/integrator/sigma_estimation.cc
    ../spotfinder/shmread.cc
    ../spotfinder/cbfread.cc
)

target_include_directories(integrator
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../spotfinder
)

target_link_libraries(integrator
    PRIVATE
    predictor
    fmt::fmt
    h5read
    argparse
    standalone
    LZ4::LZ4
    Bitshuffle::bitshuffle
    CUDA::cudart
    lodepng
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    dx2
    Eigen3::Eigen
    ffs_version
    ffs_common
    ffs_cli
    cuda_parser
)

# Allow CUDA to use multi-file device variables
set_property(TARGET integrator PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(integrator PRIVATE "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
target_compile_options(integrator PRIVATE "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>>:--generate-line-info>")

install(TARGETS integrator RUNTIME DESTINATION ${FFS_INSTALL_BINDIR} COMPONENT ffs)

add_executable(ssx_integrate
    ssx_integrator.cc
    ellipsoid.cu
    background.cu
    ${CMAKE_SOURCE_DIR}/src/integrator/extent.cc
    ../spotfinder/shmread.cc
    ../spotfinder/cbfread.cc
)

target_include_directories(ssx_integrate
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../spotfinder
)


target_link_libraries(ssx_integrate
    PRIVATE
    predictor
    ssx_integrator
    fmt::fmt
    h5read
    argparse
    standalone
    LZ4::LZ4
    Bitshuffle::bitshuffle
    CUDA::cudart
    lodepng
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    dx2
    Eigen3::Eigen
    ffs_version
    ffs_common
    ffs_cli
    cuda_parser
)

# Allow CUDA to use multi-file device variables
set_property(TARGET ssx_integrate PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(ssx_integrate PRIVATE "$<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>")
target_compile_options(ssx_integrate PRIVATE "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:Debug>,$<CONFIG:RelWithDebInfo>>>:--generate-line-info>")

install(TARGETS ssx_integrate RUNTIME DESTINATION ${FFS_INSTALL_BINDIR} COMPONENT ffs)

add_subdirectory(ssx)
add_subdirectory(tests)
