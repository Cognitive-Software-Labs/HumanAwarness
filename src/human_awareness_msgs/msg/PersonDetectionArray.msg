std_msgs/Header header

# Size of the image every detection's pixel coordinates refer to; 0 = unknown
# (a producer that doesn't fill it in).
uint32 image_width
uint32 image_height

# Frame of every detection's position_* / velocity_* / heading_deg, from
# human_trajectory (docs/context/trajectory.md): its world_frame (e.g. "odom"),
# or "camera_ground" (a floor frame under a static camera, no tf). "" = no
# positions in this message.
string position_frame
# What the robot's future motion in the collision check came from:
# "path" (planned path), "velocity" (robot's own motion via tf, no fresh
# plan), "static" (no tf: robot stays put), "" = no collision check.
string robot_motion_source

human_awareness_msgs/PersonDetection[] detections
