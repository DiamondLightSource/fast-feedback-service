#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <dx2/detector.hpp>
#include <dx2/reflection.hpp>
#include <optional>

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Vector3i;

void simple_still_reflection_predictor(const Vector3d s0,
                                       const Matrix3d UB,
                                       const Panel &panel,
                                       ReflectionTable &reflections);