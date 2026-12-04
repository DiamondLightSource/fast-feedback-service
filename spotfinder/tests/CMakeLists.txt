include(GoogleTest)

# Header-only Boost.Graph is the reference labelling in the parity tests
find_package(Boost REQUIRED)

add_executable(test_connected_components
    test_connected_components.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../connected_components/connected_components.cc
)
target_include_directories(test_connected_components PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../connected_components
)
target_link_libraries(test_connected_components PRIVATE
    ffs_common
    dx2
    h5read
    Boost::headers
    GTest::gtest_main
    Eigen3::Eigen
    spdlog::spdlog
    nlohmann_json::nlohmann_json
    CUDA::cudart
    lodepng
)

gtest_discover_tests(test_connected_components PROPERTIES LABELS "spotfinder-tests")

add_executable(test_dispersion test_dispersion.cc)
target_include_directories(test_dispersion PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_dispersion PRIVATE
    GTest::gtest_main
)

gtest_discover_tests(test_dispersion PROPERTIES LABELS "spotfinder-tests")

add_executable(test_disjoint_sets test_disjoint_sets.cc)
target_include_directories(test_disjoint_sets PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../connected_components
)
target_link_libraries(test_disjoint_sets PRIVATE
    Boost::headers
    GTest::gtest_main
)

gtest_discover_tests(test_disjoint_sets PROPERTIES LABELS "spotfinder-tests")
