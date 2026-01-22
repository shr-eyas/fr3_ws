#!/usr/bin/env python3
import rospy
import actionlib
from franka_gripper.msg import GraspAction, GraspGoal, GraspEpsilon

rospy.init_node("franka_hold_object")

client = actionlib.SimpleActionClient("/franka_gripper/grasp", GraspAction)
client.wait_for_server()

goal = GraspGoal()
goal.width = 0.045          
goal.epsilon = GraspEpsilon(inner=0.005, outer=0.005)
goal.speed = 0.1           
goal.force = 50.0          

client.send_goal_and_wait(goal)
rospy.loginfo("Grasp done; gripper will keep holding unless commanded otherwise.")

rospy.spin()
