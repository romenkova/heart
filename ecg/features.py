import numpy as np
import pywt

RR_NAMES = ["pre_rr", "post_rr", "local_rr", "pre_rr_norm", "post_rr_norm", "local_rr_norm"]


def handcrafted(waves, rr):
    """RR intervals + wavelet approximation of the beat shape + amplitude stats."""
    approx = pywt.wavedec(waves, "db1", level=3, axis=1)[0]
    stats = np.column_stack([waves.max(1), waves.min(1), waves.std(1)])
    return np.hstack([rr, approx, stats])
