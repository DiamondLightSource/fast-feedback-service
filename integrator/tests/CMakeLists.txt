include(GoogleTest)

add_executable(test_background_pool test_background_pool.cu ../background.cu)
target_include_directories(test_background_pool PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_link_libraries(test_background_pool PRIVATE
    ffs_common
    dx2::dx2
    GTest::gtest_main
    Eigen3::Eigen
    spdlog::spdlog
    CUDA::cudart
    lodepng
)

set_source_files_properties(../kabsch.cu ../background.cu PROPERTIES LANGUAGE CUDA)

add_executable(test_kabsch test_kabsch.cc ../kabsch.cu ../background.cu
    ${CMAKE_SOURCE_DIR}/src/integrator/extent.cc)
target_include_directories(test_kabsch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_link_libraries(test_kabsch PRIVATE
    ffs_common
    dx2::dx2
    ffs_image
    GTest::gtest_main
    Eigen3::Eigen
    spdlog::spdlog
    nlohmann_json::nlohmann_json
    CUDA::cudart
    lodepng
)
set_property(TARGET test_kabsch PROPERTY CUDA_SEPARABLE_COMPILATION ON)

gtest_discover_tests(test_background_pool PROPERTIES LABELS "integrator-tests")
gtest_discover_tests(test_kabsch PROPERTIES LABELS "integrator-tests")
