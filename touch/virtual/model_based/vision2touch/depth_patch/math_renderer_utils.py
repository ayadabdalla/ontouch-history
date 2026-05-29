import numpy as np
import logging

def maybe_deg2rad(q):
    if float(np.max(np.abs(q))) > (2*np.pi + 0.2):
        logging.info("Detected degrees in joint file; converting to radians.")
        q = np.deg2rad(q)
    return q

def rmat_to_quat_wxyz(R):
    m00,m01,m02 = R[0]; m10,m11,m12 = R[1]; m20,m21,m22 = R[2]
    trace = m00+m11+m22
    if trace > 0:
        s = np.sqrt(trace+1.0)*2.0
        w = 0.25*s
        x = (m21 - m12)/s
        y = (m02 - m20)/s
        z = (m10 - m01)/s
    else:
        if (m00 > m11) and (m00 > m22):
            s = np.sqrt(1.0 + m00 - m11 - m22)*2.0
            w = (m21 - m12)/s
            x = 0.25*s
            y = (m01 + m10)/s
            z = (m02 + m20)/s
        elif m11 > m22:
            s = np.sqrt(1.0 + m11 - m00 - m22)*2.0
            w = (m02 - m20)/s
            x = (m01 + m10)/s
            y = 0.25*s
            z = (m12 + m21)/s
        else:
            s = np.sqrt(1.0 + m22 - m00 - m11)*2.0
            w = (m10 - m01)/s
            x = (m02 + m20)/s
            y = (m12 + m21)/s
            z = 0.25*s
    q = np.array([w,x,y,z], dtype=float)
    q /= np.linalg.norm(q) + 1e-12
    return q