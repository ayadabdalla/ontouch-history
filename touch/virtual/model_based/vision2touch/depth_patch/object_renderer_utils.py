import logging
import os
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np


def make_scaled_mesh_obj(src_mesh_path: str, pca_scale_matrix: np.ndarray,
                         mesh_scale: float, out_path: str) -> str:
    """Write a pre-scaled, centred OBJ that matches what the ICP tracker used.

    Applies ``mesh_scale`` (uniform) then ``pca_scale_matrix`` (3×3) to the
    source mesh vertices — identical to what icp_track_recordings does
    on-the-fly — and writes the result to ``out_path``.
    """
    import open3d as o3d
    mesh_o3d = o3d.io.read_triangle_mesh(src_mesh_path)
    mesh_o3d.scale(mesh_scale, center=[0, 0, 0])
    vertices = np.asarray(mesh_o3d.vertices)
    centroid = vertices.mean(axis=0)
    vertices = (vertices - centroid) @ pca_scale_matrix.T
    mesh_o3d.vertices = o3d.utility.Vector3dVector(vertices)
    mesh_o3d.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, mesh_o3d)
    logging.info("Wrote pre-scaled mesh OBJ: %s  (mesh_scale=%.4g)", out_path, mesh_scale)
    return out_path


def find_source_mesh(threed_object_dir: str, pose_keys) -> str | None:
    """First ``<threed_object_dir>/<key>/mesh.ply`` that exists, in pose-key order."""
    for key in pose_keys:
        candidate = os.path.join(threed_object_dir, key, "mesh.ply")
        if os.path.isfile(candidate):
            logging.info("Using mesh from key '%s': %s", key, candidate)
            return candidate
    return None


def patch_object_mesh_in_xml(xml_path: str, replacement_mesh_path: str, scale=None, object_body_name: str = "strawberry") -> str:
    """
    Parse the MuJoCo XML, replace the mesh file used by the object body whose
    name contains object_body_name (case-insensitive) with an absolute path to
    replacement_mesh_path, and return the modified XML string.

    Only the target mesh is changed; all other paths are left as-is so that the
    caller can write the result to a temp file in the same directory as xml_path
    and load with MjModel.from_xml_path(), preserving normal include/asset resolution.

    Args:
        scale: optional uniform float or (3,) array to set as the mesh scale attribute.
               If None, any existing scale attribute is removed.
        object_body_name: substring matched (case-insensitive) against body and mesh names.
    """
    import numpy as np
    replacement_mesh_abs = os.path.abspath(replacement_mesh_path)
    name_lower = object_body_name.lower()

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Find mesh names referenced by geoms inside the target body
    target_mesh_names = set()
    for body in root.iter('body'):
        if name_lower in body.get('name', '').lower():
            for geom in body.iter('geom'):
                m = geom.get('mesh')
                if m:
                    target_mesh_names.add(m)

    # Fallback: search mesh asset names directly
    if not target_mesh_names:
        for mesh in root.iter('mesh'):
            if name_lower in mesh.get('name', '').lower():
                target_mesh_names.add(mesh.get('name', ''))

    if not target_mesh_names:
        logging.warning("patch_object_mesh_in_xml: no '%s' mesh found — replacement not applied", object_body_name)

    # Format scale for MuJoCo XML: "sx sy sz"
    scale_str = None
    if scale is not None:
        s = np.asarray(scale, dtype=float).flatten()
        scale_str = " ".join(f"{v:.10g}" for v in (s if len(s) == 3 else np.repeat(s[0], 3)))

    for mesh in root.iter('mesh'):
        if mesh.get('name', '') in target_mesh_names:
            mesh.set('file', replacement_mesh_abs)
            if scale_str is not None:
                mesh.set('scale', scale_str)
            else:
                mesh.attrib.pop('scale', None)
            logging.info("patch_object_mesh_in_xml: replaced mesh '%s' -> %s (scale=%s)",
                         mesh.get('name'), replacement_mesh_abs, scale_str or "none")

    return ET.tostring(root, encoding='unicode')

def find_object_body(model, object_body_name: str = "strawberry"):
    name_lower = object_body_name.lower()
    candidates = []
    for b in range(model.nbody):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or ""
        if name_lower in name.lower():
            candidates.append(b)
    if not candidates:
        for g in range(model.ngeom):
            gname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) or ""
            if name_lower in gname.lower():
                candidates.append(int(model.geom_bodyid[g]))
    # Fallback: search mesh asset names, then find the body via its geom
    # (mirrors the fallback in patch_object_mesh_in_xml)
    if not candidates:
        for m in range(model.nmesh):
            mname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_MESH, m) or ""
            if name_lower in mname.lower():
                for g in range(model.ngeom):
                    if (model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
                            and model.geom_dataid[g] == m):
                        candidates.append(int(model.geom_bodyid[g]))
    if not candidates:
        logging.warning("No '%s' body found. Will skip object motion.", object_body_name)
        return None
    body_id = candidates[0]
    name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body_id)
    mocap_id = model.body_mocapid[body_id]
    if mocap_id >= 0:
        logging.info(f"Using mocap control for '{name}', mocap_id={mocap_id}.")
        return ("mocap", body_id, int(mocap_id), name)
    jadr = model.body_jntadr[body_id]
    jnum = model.body_jntnum[body_id]
    for k in range(jnum):
        j = jadr + k
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            qadr = model.jnt_qposadr[j]
            logging.info(f"Using FREE-JOINT control for '{name}', qposadr={qadr}.")
            return ("free", body_id, int(qadr), name)
    logging.warning(f"Body '{name}' has neither mocap nor free joint; cannot move it programmatically.")
    return None