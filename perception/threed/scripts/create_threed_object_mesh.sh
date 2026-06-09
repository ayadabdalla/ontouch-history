#!/bin/bash
# Usage: ./create_threed_object_mesh.sh [path/to/create_threed_object_mesh.yaml]
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG="${1:-$SCRIPT_DIR/../cfg/create_threed_object_mesh.yaml}"

echo "=== Step 1/2: selecting best frames ==="
python "$SCRIPT_DIR/retrieve_closest_frame_with_highest_n_per_camera.py" "$CFG"

echo ""
echo "=== Step 2/2: SAM3D inference + colored mesh ==="
python "$SCRIPT_DIR/sam3d/sam3d_infer_collection_best_mesh.py" "$CFG"
