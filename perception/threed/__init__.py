from perception.threed.icp_tracker import OnlinePoseTracker, SingleObjectPoseTracker
from perception.threed.rgbd_object_pose_estimator import RGBDObjectPoseEstimator
from perception.threed.o3d_utils import ContinuousO3DViewer
from perception.threed.o3d_utils import pick_reference_indices

# Heavy optional backends: importable only when their external deps are
# installed (same silent-skip policy as config.registry._try_register).
try:
    from perception.threed.sam3d_pose_estimator import SAM3DPoseEstimator
except ImportError:
    SAM3DPoseEstimator = None

try:
    from perception.threed.foundationpose_pose_estimator import FoundationPoseEstimator
except ImportError:
    FoundationPoseEstimator = None
