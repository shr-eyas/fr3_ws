// Copyright (c) 2025
// Apache-2.0
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/multi_interface_controller.h>
#include <hardware_interface/joint_command_interface.h>
#include <hardware_interface/robot_hw.h>
#include <realtime_tools/realtime_publisher.h>
#include <ros/node_handle.h>
#include <ros/time.h>

#include <franka_hw/franka_model_interface.h>
#include <franka_hw/franka_cartesian_command_interface.h>
#include <franka_hw/trigger_rate.h>

namespace fr3_controllers {

/**
 * MoveToStartController (joint-impedance + min-jerk reference)
 *
 * ROS params:
 *  - arm_id            (string, required)
 *  - joint_names       (string[7], required)
 *  - k_gains           (double[7], required)
 *  - d_gains           (double[7], required)
 *  - home_positions    (double[7], optional; default Franka start pose)
 *  - move_duration     (double seconds, default 3.0)
 *  - goal_tolerance    (double rad, default 1e-3)
 *  - coriolis_factor   (double, default 1.0)
 *  - publish_rate      (double Hz, default 30.0)
 */
class MoveToStartController
    : public controller_interface::MultiInterfaceController<
          franka_hw::FrankaModelInterface,
          hardware_interface::EffortJointInterface,
          franka_hw::FrankaPoseCartesianInterface> {
 public:
  bool init(hardware_interface::RobotHW* robot_hw, ros::NodeHandle& node_handle) override;
  void starting(const ros::Time&) override;
  void update(const ros::Time&, const ros::Duration& period) override;
  void stopping(const ros::Time&) override;

 private:
  std::array<double, 7> saturateTorqueRate(const std::array<double, 7>& tau_d_calculated,
                                           const std::array<double, 7>& tau_J_d);

  // Interfaces
  std::unique_ptr<franka_hw::FrankaModelHandle> model_handle_;
  std::unique_ptr<franka_hw::FrankaCartesianPoseHandle> cartesian_pose_handle_;
  std::vector<hardware_interface::JointHandle> joint_handles_;

  // Params
  std::array<double, 7> home_positions_{
      {0.0, -M_PI_4, 0.0, -3.0 * M_PI_4, 0.0, M_PI_2, M_PI_4}};
  std::vector<double> k_gains_;
  std::vector<double> d_gains_;
  double move_duration_{3.0};
  double goal_tolerance_{1e-3};
  double coriolis_factor_{1.0};

  // Trajectory state
  std::array<double, 7> q0_{};
  std::array<double, 7> dq_total_{};
  std::array<double, 7> q_des_{};
  std::array<double, 7> dq_des_{};
  double t_{0.0};
  bool at_goal_{false};

  // Cartesian hold pose to avoid motion-generator aborts
  std::array<double, 16> initial_pose_{};

  // Runtime
  franka_hw::TriggerRate rate_trigger_{30.0};
  std::array<double, 7> last_tau_d_{};

  // Constants
  static constexpr double kDeltaTauMax{1.0};  // Nm per cycle at 1 kHz
};

}  // namespace fr3_controllers
