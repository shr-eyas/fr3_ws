// Copyright (c) 2025
// Apache-2.0

#include <cmath>
#include <memory>

#include <controller_interface/controller_base.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>

#include <franka/robot_state.h>
#include <fr3_controllers/move_to_start_controller.h>

namespace fr3_controllers {

bool MoveToStartController::init(hardware_interface::RobotHW* robot_hw,
                                 ros::NodeHandle& node_handle) {
  // Required params
  std::string arm_id;
  if (!node_handle.getParam("arm_id", arm_id)) {
    ROS_ERROR("MoveToStartController: arm_id not provided");
    return false;
  }
  std::vector<std::string> joint_names;
  if (!node_handle.getParam("joint_names", joint_names) || joint_names.size() != 7) {
    ROS_ERROR("MoveToStartController: joint_names[7] required");
    return false;
  }
  if (!node_handle.getParam("k_gains", k_gains_) || k_gains_.size() != 7) {
    ROS_ERROR("MoveToStartController: k_gains[7] required");
    return false;
  }
  if (!node_handle.getParam("d_gains", d_gains_) || d_gains_.size() != 7) {
    ROS_ERROR("MoveToStartController: d_gains[7] required");
    return false;
  }

  // Optional params
  std::vector<double> home_vec;
  if (node_handle.getParam("home_positions", home_vec)) {
    if (home_vec.size() != 7) {
      ROS_ERROR("MoveToStartController: home_positions must have 7 elements");
      return false;
    }
    for (size_t i = 0; i < 7; ++i) home_positions_[i] = home_vec[i];
  }
  node_handle.param("move_duration", move_duration_, 3.0);
  node_handle.param("goal_tolerance", goal_tolerance_, 1e-3);
  node_handle.param("coriolis_factor", coriolis_factor_, 1.0);
  double publish_rate{30.0};
  node_handle.param("publish_rate", publish_rate, 30.0);
  rate_trigger_ = franka_hw::TriggerRate(publish_rate);

  if (move_duration_ <= 0.0) {
    ROS_ERROR("MoveToStartController: move_duration must be > 0");
    return false;
  }

  // Interfaces: model, pose, effort
  auto* model_interface = robot_hw->get<franka_hw::FrankaModelInterface>();
  if (!model_interface) {
    ROS_ERROR("MoveToStartController: no FrankaModelInterface");
    return false;
  }
  try {
    model_handle_ = std::make_unique<franka_hw::FrankaModelHandle>(
        model_interface->getHandle(arm_id + "_model"));
  } catch (const hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM("MoveToStartController: model handle error: " << ex.what());
    return false;
  }

  auto* cartesian_pose_interface = robot_hw->get<franka_hw::FrankaPoseCartesianInterface>();
  if (!cartesian_pose_interface) {
    ROS_ERROR("MoveToStartController: no FrankaPoseCartesianInterface");
    return false;
  }
  try {
    cartesian_pose_handle_ = std::make_unique<franka_hw::FrankaCartesianPoseHandle>(
        cartesian_pose_interface->getHandle(arm_id + "_robot"));
  } catch (const hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM("MoveToStartController: cartesian pose handle error: " << ex.what());
    return false;
  }

  auto* effort_joint_interface = robot_hw->get<hardware_interface::EffortJointInterface>();
  if (!effort_joint_interface) {
    ROS_ERROR("MoveToStartController: no EffortJointInterface");
    return false;
  }
  try {
    joint_handles_.reserve(7);
    for (const auto& n : joint_names) {
      joint_handles_.push_back(effort_joint_interface->getHandle(n));
    }
  } catch (const hardware_interface::HardwareInterfaceException& ex) {
    ROS_ERROR_STREAM("MoveToStartController: joint handle error: " << ex.what());
    return false;
  }

  std::fill(last_tau_d_.begin(), last_tau_d_.end(), 0.0);
  return true;
}

void MoveToStartController::starting(const ros::Time& /*time*/) {
  // Latch current desired EE pose and seed torques
  initial_pose_ = cartesian_pose_handle_->getRobotState().O_T_EE_d;
  const auto rs0 = cartesian_pose_handle_->getRobotState();
  for (size_t i = 0; i < 7; ++i) last_tau_d_[i] = rs0.tau_J_d[i];

  // Capture start joints and deltas
  for (size_t i = 0; i < 7; ++i) q0_[i] = joint_handles_[i].getPosition();
  for (size_t i = 0; i < 7; ++i) dq_total_[i] = home_positions_[i] - q0_[i];

  // Goal test
  at_goal_ = true;
  for (size_t i = 0; i < 7; ++i) {
    if (std::fabs(dq_total_[i]) > goal_tolerance_) { at_goal_ = false; break; }
  }

  t_ = 0.0;
  q_des_ = q0_;
  std::fill(dq_des_.begin(), dq_des_.end(), 0.0);
}

void MoveToStartController::update(const ros::Time& /*time*/,
                                   const ros::Duration& period) {
  // Read state and dynamics
  franka::RobotState robot_state = cartesian_pose_handle_->getRobotState();
  // Feed the cartesian motion generator every cycle to prevent discontinuities
  cartesian_pose_handle_->setCommand(initial_pose_);
  std::array<double, 7> coriolis = model_handle_->getCoriolis();
  // gravity is intentionally not used

  // Generate min-jerk reference
  if (!at_goal_) {
    t_ += period.toSec();
    double tau = t_ / move_duration_;
    if (tau < 0.0) tau = 0.0;
    if (tau > 1.0) tau = 1.0;
    const double s    = 10.0 * std::pow(tau, 3) - 15.0 * std::pow(tau, 4) + 6.0 * std::pow(tau, 5);
    const double sdot = (30.0 * std::pow(tau, 2) - 60.0 * std::pow(tau, 3) + 30.0 * std::pow(tau, 4)) / move_duration_;

    for (size_t i = 0; i < 7; ++i) {
      q_des_[i]  = q0_[i] + dq_total_[i] * s;
      dq_des_[i] = dq_total_[i] * sdot;
    }
    if (tau >= 1.0) at_goal_ = true;
  } else {
    for (size_t i = 0; i < 7; ++i) { q_des_[i] = home_positions_[i]; dq_des_[i] = 0.0; }
  }

  // Impedance torques with coriolis only, no gravity
  std::array<double, 7> tau_d_calculated{};
  for (size_t i = 0; i < 7; ++i) {
    const double e  = q_des_[i]  - robot_state.q[i];
    const double ed = dq_des_[i] - robot_state.dq[i];
    tau_d_calculated[i] = coriolis_factor_ * coriolis[i]
                        + k_gains_[i] * e
                        + d_gains_[i] * ed;
  }

  // Torque-rate limit vs last desired (tau_J_d)
  std::array<double, 7> tau_d_saturated =
      saturateTorqueRate(tau_d_calculated, robot_state.tau_J_d);

  for (size_t i = 0; i < 7; ++i) {
    joint_handles_[i].setCommand(tau_d_saturated[i]);
    last_tau_d_[i] = tau_d_saturated[i];
  }
}

void MoveToStartController::stopping(const ros::Time& /*time*/) {
  // Hold around home with K,D only (no gravity), keep pose stream
  cartesian_pose_handle_->setCommand(initial_pose_);
  franka::RobotState rs = cartesian_pose_handle_->getRobotState();
  for (size_t i = 0; i < 7; ++i) {
    const double e  = home_positions_[i] - rs.q[i];
    const double ed = -rs.dq[i];
    double tau = k_gains_[i] * e + d_gains_[i] * ed;
    joint_handles_[i].setCommand(tau);
  }
}

std::array<double, 7> MoveToStartController::saturateTorqueRate(
    const std::array<double, 7>& tau_d_calculated,
    const std::array<double, 7>& tau_J_d) {
  std::array<double, 7> tau_d_saturated{};
  for (size_t i = 0; i < 7; i++) {
    double difference = tau_d_calculated[i] - tau_J_d[i];
    if (difference >  kDeltaTauMax) difference =  kDeltaTauMax;
    if (difference < -kDeltaTauMax) difference = -kDeltaTauMax;
    tau_d_saturated[i] = tau_J_d[i] + difference;
  }
  return tau_d_saturated;
}

}  // namespace fr3_controllers

PLUGINLIB_EXPORT_CLASS(fr3_controllers::MoveToStartController,
                       controller_interface::ControllerBase)
