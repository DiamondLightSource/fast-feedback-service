#pragma once
#include <Eigen/Dense>

using Eigen::Matrix3d;
using Eigen::Vector3d;

Matrix3d dR_from_axis_and_angle(Vector3d axis_, double angle);

Matrix3d axis_and_angle_as_rot(Vector3d axis, double angle);