#!/bin/bash
# Usage: ./run_threed_object_poses.sh [path/to/threed_object_poses.yaml]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${1:-$SCRIPT_DIR/../conf/threed_object_poses.yaml}"

echo "=== Step 1/2: selecting best frames ==="
python "$SCRIPT_DIR/retrieve_closest_frame_with_highest_n_per_camera.py" "$CFG"

echo ""
echo "=== Step 2/2: SAM3D inference + colored mesh ==="
python "$SCRIPT_DIR/../../../perception/threed/scripts/sam3d_infer_collection_best_mesh.py" "$CFG"
