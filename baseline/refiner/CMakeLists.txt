project(refiner CXX)

set(CMAKE_CXX_STANDARD 20)

find_package (Threads REQUIRED)
find_package(gemmi CONFIG REQUIRED)
find_package(Eigen3 REQUIRED)

# Spot prediction compiled once and linked, rather than source-included.
add_library(refiner STATIC
    ${CMAKE_SOURCE_DIR}/src/refiner/beam_parameterisation.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/cell_parameterisation.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/detector_parameterisation.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/gradients_calculator.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/orientation_parameterisation.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/refinement_utils.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/stills_gradients_calculator.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/stills_target.cc
    ${CMAKE_SOURCE_DIR}/src/refiner/target.cc
)
target_include_directories(refiner
    PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(refiner
    PUBLIC
    dx2
    Eigen3::Eigen
    gemmi::gemmi_cpp
    predictor
)

add_subdirectory(tests)
