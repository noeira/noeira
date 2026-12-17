"""Perception in simulation: sensors as data, mounted on any body of any model.

The point of this package is to choose hardware with the simulator before
buying it, so nothing here is written for one sensor or one robot:

  lidar.mojo        `LidarSpec` (a scan pattern + range window + noise, read
                    from a text file — see `zoo/`), `LidarMount` (a pose on
                    any body), the sensor-frame directions, the noise model
  depth.mojo        `DepthCameraSpec` (pinhole intrinsics + ideal / stereo / ToF
                    error model, `zoo/*.depth`), pixel directions, unprojection
  depth_scan.mojo   the depth image: `depth_scan_cpu`, `BatchedDepthCamera`,
                    a mount from an MJCF `<camera>`
  spec_text.mojo    the `key = value` reader every spec file uses
  sensor_scene.mojo `SensorScene`: a ray-ready copy of a scene (triangle soup
                    sized automatically) that a scan reads beside the simulator
  localise.mojo     `Odometry` (drifting dead reckoning, `zoo/*.odom`), a
                    `LikelihoodField` from a map, `correlative_match`
  slam.mojo         `ScanToMapSlam`: predict / match / insert (motion filter),
                    or localisation in a frozen prior map
  places.mojo       `PlaceMap` (labelled returns per object), oriented
                    footprints, approach points that face into the room
  pose_memory.mojo  `PoseMemory`: posed references retrieved by pose (within a
                    radius, best aligned, nearest), and `sample_poses`: camera
                    poses over a `NavGrid`'s free cells to fill it with
  tour_log.mojo     the log of a stop-and-scan tour (a camera on a pan and tilt
                    neck at measured stations): writer, reader, the camera's
                    pose, and `check_tour`, which names what makes it unusable.
  tour_rig.mojo     what records a tour on a head: the cameras, the neck, the
                    clock, a still frame of every stream, a sweep's plan.
                    Imported by name (it brings the camera and servo shims).
  tour_calibration.mojo  a head's cameras calibrated from a tour in which a
                    ChArUco board stands still while the head sweeps: lenses,
                    the pair, and the neck checked against the images.
                    Imported by name (it brings the OpenCV shim).
  look_at.mojo      where to send a pan and tilt neck so that the head looks
                    at a pixel or along a bearing: `pixel_bearing`, `look_at`,
                    `turn_to`, clamped to the neck's range, with a dead zone.
  voice_person.mojo `person_toward`: among a detector's person boxes, the one
                    nearest a voice's azimuth (imported by its path, like
                    `detections.mojo`).
  objects.mojo      an object of KNOWN size from the depth returns labelled as
                    it: `fit_box_on_floor` (place and heading from one image),
                    `track_box` (the 6-DoF pose at every image, also in the
                    hands), `find_box` (found again from its returns alone)
  detector.mojo     NOT re-exported here (it pulls SAM 3 and the GPU in):
                    `Sam3Service` (words -> masks on the camera's RGB, in this
                    process on its own thread), `mask_place`, and
                    `detections_endpoints_world` (registered depth -> the
                    labelled returns `PlaceMap.add_scan` takes) — P3 step 2
  occupancy.mojo    `VoxelMap`: a log-odds voxel band from scans / depth images,
                    projected to the 2D obstacle cells `nav2d.NavGrid` takes
                    `limit_hit_range`: a depth camera's far returns only clear
                    (the map it is localised in — see `slam.mojo`)
  lidar_scan.mojo   the scan itself over `Model`/`Data`: `lidar_scan_cpu` and
                    `BatchedLidar` (one GPU thread per lane x ray), both on
                    `physics3d.ray.ray_model` (= MuJoCo's `mj_ray`)

Gated against MuJoCo's own `mj_ray` (tests/perception/).
"""

from .lidar import (
    LidarSpec,
    LidarMount,
    LIDAR_FAN,
    LIDAR_RINGS,
    LIDAR_SPIRAL,
    LIDAR_NO_RETURN,
    lidar_spec_from_text,
    load_lidar_spec,
    lidar_directions,
    lidar_uniforms,
    lidar_return,
)
from .lidar_scan import (
    lidar_cast,
    lidar_mount_world,
    lidar_scan_cpu,
    BatchedLidar,
)
from .lidar_scan import mount_world_pose
from .depth import (
    DepthCameraSpec,
    DEPTH_IDEAL,
    DEPTH_STEREO,
    DEPTH_TOF,
    depth_spec_from_text,
    load_depth_spec,
    depth_spec_pinhole_fovy,
    depth_directions,
    depth_to_points,
    depth_return,
)
from .depth_scan import (
    depth_mount_from_mjcf_camera,
    depth_cast,
    depth_scan_cpu,
    BatchedDepthCamera,
)
from .occupancy import (
    VoxelMap, scan_endpoints_world, scan_endpoints_world_labelled, depth_endpoints_world, limit_hit_range,
)
from .sensor_scene import SensorScene, ray_ready_dims
from .localise import (
    OdometrySpec, Odometry, odometry_spec_from_text, load_odometry_spec,
    LikelihoodField, Match, correlative_match, wrap_angle, base_frame_points, retarget_scan,
)
from .slam import ScanToMapSlam
from .places import (
    PlaceMap, PlaceBox, Approach, oriented_box, box_in_frame, dominant_orientation, NO_FRAME,
    choose_approach, free_centroid,
)
from .pose_memory import (
    RefPose, Retrieval, PoseMemory, PoseBand, navigable_cells, navigable_area, pose_count, sample_poses,
)
from .tour_log import (
    TourStream, NeckChain, TourSweep, TourSession, TourPlacement, StreamStamp, TourFrame, TourWriter, Tour,
    TourViews, TourLimits, TourReport, create_tour, resume_tour, read_tour, check_tour, tour_views,
    tour_camera_pose, tour_pose, TourPose, TourLean,
)
from .look_at import (
    Bearing, LookLens, LookLimits, NeckGoal, azimuth_gap, box_head_pixel, look_at, pixel_bearing, turn_to,
)
from .objects import (
    BoxOnFloor, BoxPose, yaw_nearest, fit_box_on_floor, refine_box_on_floor,
    carry_box, track_box, box_lowest, returns_off_box, returns_centre, find_box,
)
