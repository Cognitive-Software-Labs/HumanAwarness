# One detected (and optionally tracked) person: bounding box + pose
# keypoints, in image pixel coordinates.

int32 track_id                      # -1 if not tracked
string state                        # "" if not tracked, else the human_tracking
                                     # lifecycle state (ACTIVE/LOST_KALMAN/LOST_GALLERY)
int32[] merged_track_ids             # from human_tracking: earlier track_ids of this same
                                     # person, short-lived tracks that reconciliation later
                                     # folded into this identity. Listed every message while
                                     # this identity lives (not just the merge frame), so a
                                     # dropped message doesn't lose a merge. A consumer keeping
                                     # per-id state moves each listed id's state onto track_id.
float32 confidence                  # overall detection confidence [0.0, 1.0]

# Bounding box, top-left origin, pixel coordinates.
float32 bbox_x
float32 bbox_y
float32 bbox_width
float32 bbox_height

human_awareness_msgs/Keypoint2D[] keypoints   # COCO-17 order

# Head pose, from human_head_pose (all zero/false if head_pose_valid is false -
# no head crop could be extracted this frame, e.g. shoulders not confident, or
# a LOST_KALMAN/LOST_GALLERY track, whose keypoints are from its last match).
bool head_pose_valid
float32 head_yaw_deg     # 6DRepNet360 output, degrees, full -180..180 range; relative to the
                          # camera-to-head ray, not the optical axis (0 = facing the camera
                          # wherever the person is in frame; + = toward image-left)
float32 head_pitch_deg   # same ray-relative frame; + = up
float32 head_roll_deg
float32 bearing_deg      # this person's azimuth from the camera's optical axis (informational;
                          # no angle below subtracts it, the head angles are already ray-relative)
float32 gaze_robot_deg   # unsigned 3D angle, 0..180, between where the person faces and the
                          # direction from their head to the camera (~0 = facing the camera,
                          # ~90 = profile or head tilted far up/down, ~180 = facing away), from
                          # yaw AND pitch. From head pose alone, or from the iris direction when
                          # gaze_source is "iris" (see human_gaze/fusion.py); always populated
                          # whenever head_pose_valid is true - gaze_source distinguishes which.
                          # The robot's own centre, offset from the camera, is in
                          # theta_to_robot_deg below.

# Iris/gaze, from human_gaze (all zero/false, gaze_source "head", if
# iris_valid is false - gating failed this frame, or head is turned too far
# for eyes to be usable; see docs/context/gaze.md). Left at the defaults
# (gaze_source "") when head_pose_valid is false: gaze isn't attempted then.
bool iris_valid           # an iris reading was gated through and estimated this frame
bool iris_fixating        # iris_valid *and* held steady long enough to trust (see fixation.py)
string gaze_source        # "head" or "iris" - which signal produced gaze_robot_deg above
float32 iris_yaw_deg      # fixation-confirmed, filtered iris gaze yaw, degrees, ray-relative like head_yaw_deg - 0 if not iris_fixating
string gaze_gate_reason   # why the iris path did or didn't run this frame ("ok", "eyes too small", ...) - diagnostic only
float32 iris_offset -1.0  # eye widths between the iris and where it'd sit looking at the camera; -1 = no face landmarks
bool eyes_averted         # iris_offset over iris_veto_max_offset: direct_contact was forced false

# Phase-2 geometric decision (human_gaze/geometric_decision.py, docs/context/gaze.md):
# replaces a flat threshold on gaze_robot_deg with a real cone test around the
# robot's physical size at the person's actual distance - accounting for
# the camera not necessarily being mounted exactly at the robot's own
# center (config/robot_rig.yaml's camera_offset_*). All zero/false if no
# reference pixel (nose or both eyes) was confident enough to even try -
# check iris_valid/head_pose_valid first. camera_height_m/robot_radius_m/
# camera_offset_* etc. are placeholder values until calibrated on the real
# deployment rig - see docs/context/gaze.md before trusting these on real
# footage.
float32 distance_m        # estimated distance from the PERSON to the ROBOT (not the camera), meters; 0 if no estimate was possible
string distance_method    # which tier produced the underlying camera-to-person measurement: "ground_plane" | "shoulder_width" | "height" | "none"
float32 theta_to_robot_deg  # 3D angle between the person's gaze vector and the true direction to the robot's centre;
                            # equals gaze_robot_deg when the robot is at the camera (all camera_offset_* zero)
bool sees_robot            # robot in their field of view (peripheral included): theta_to_robot_deg within the robot's cone + peripheral_buffer_deg (+ head_only_extra_deg if gaze_source is "head")
bool direct_contact        # a clear look at the robot: theta_to_robot_deg within theta_contact_deg, eyes readable (gated through) and not averted

# Position and motion on the floor, from human_trajectory (requirements G1-G3,
# docs/context/trajectory.md), in PersonDetectionArray.position_frame (x, y
# on the floor plane; with tf, the world frame such as odom, so the robot's
# own motion is taken out). Valid only on a frame where this person was
# measured (ACTIVE, a usable distance tier, camera pose known, not rejected
# as implausible); otherwise all false/zero - never a guess.
bool position_valid
float32 position_x          # m, Kalman-filtered
float32 position_y
float32 position_std_m      # 1-sigma along the filter's most uncertain direction (usually the camera ray)
string position_method      # distance tier of this frame's measurement: "ground_plane" | "shoulder_width" | "height" | ""
bool velocity_valid         # needs traj_window_s history of at least min_velocity_window_s
float32 velocity_x          # m/s, least-squares slope of the filtered positions over traj_window_s
float32 velocity_y
float32 speed_mps
bool heading_valid          # velocity_valid and speed_mps >= heading_min_speed_mps (a standing person has no heading)
float32 heading_deg         # direction of motion in position_frame, counter-clockwise from +x, -180..180
float32 velocity_std_mps    # 1-sigma of each velocity component (fit over traj_window_s); heading_valid = speed clears it

# Collision course with the robot (G4, human_trajectory): this person's
# motion against the robot's planned path (or its own motion without one,
# see PersonDetectionArray.robot_motion_source) over collision_horizon_s.
# collision_valid: on_collision_course / min_separation_m / time_to_min_separation_s
# are known - needs a position and a velocity (before the velocity is known, only
# a person already on course standing still). in_robot_path needs only a position:
# meaningful whenever position_valid and robot_motion_source is "path".
bool collision_valid
bool on_collision_course          # predicted to come within the collision clearance within the horizon (steadied per track)
bool in_robot_path                # inside the planned path's corridor ahead of the robot now (needs a path)
float32 min_separation_m          # smallest predicted person-robot distance within the horizon
float32 time_to_min_separation_s  # when that happens, seconds from this message's stamp

# Awareness, from human_awareness ("knows the robot is there"): per-track_id
# state accumulated over time from sees_robot above, not a property of this
# frame alone - see docs/context/awareness.md. Filled in for ACTIVE and LOST_*
# tracks alike. The defaults (0.5, 0) are "don't know": where a new track_id
# starts, and what a detection that never went through awareness_node carries.
float32 awareness_value 0.5       # 0..1; rises while the person sees the robot, fades over tau_awareness_s otherwise
float32 awareness_confidence 0.0  # 0..1; how much recent observation backs awareness_value - 0 = none
string awareness_evidence_source  # last evidence this person knew the robot was there: "iris"/"head" (a sees_robot
                                  # frame, by gaze_source), "gesture" (raised hand toward the robot), "reaction"
                                  # (slowed down/stepped aside as the robot came close); "" = none yet. The proximity
                                  # prior is not evidence and never shows here. Carried across LOST and merges.
float32 awareness_evidence_age_s -1.0  # seconds from that evidence's stamp to this message's header stamp
                                       # (a reaction's stamp is when it started); -1 if source is ""

# Availability over time (human_availability, AV-1..3): can the person react
# right now? Moves toward 1 - sum(weights of the active factors) with
# tau_availability_s; toward free_value (0.8) with none; back to 0.5 when the
# person can't be judged (LOST, shoulders hidden).
float32 availability_value 0.5       # 0 = fully occupied, 1 = free; 0.5 = don't know
float32 availability_confidence 0.0  # 0..1; how much recent observation backs availability_value
string[] availability_factors        # active factors by name: "phone_at_ear", "phone_in_hand",
                                     # "carrying", "pushing_cart", "in_conversation", "in_hurry"
