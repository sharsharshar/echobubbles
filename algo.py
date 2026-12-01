import h5py
import numpy as np
import matplotlib.pyplot as plt

f = h5py.File("sample_ultratrace.h5", "r")
iq = f["acquisitions/0/iq_frames"]

# one chnnel across all frames
x = iq[:, 0, 4, 67, :] # (240, 120)
dphi = x[1:] - x[:-1]
