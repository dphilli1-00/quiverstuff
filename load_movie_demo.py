import pathlib
import numpy as np
import matplotlib.pyplot as plt
from QStateMovie import load_movie

demo_movie = pathlib.Path("S:/SoftwareTesting/testMovies/regularUCBmovie/2020-06-24_13_39_48_740.qsm")
data, metadata = load_movie(filename=demo_movie)

# Works for order='F', newshape=metdata['size']
mean_img = np.mean(data, 2)
mean_img = mean_img / np.max(mean_img)
mean_trace = np.mean(np.mean(data, 0), 0)
mean_trace = mean_trace - np.min(mean_trace)
mean_trace = mean_trace / np.max(mean_trace)
# print(type(mean_img))
# print(mean_img.dtype)
fig, ax = plt.subplots(2,1, figsize=(12,8))
ax[0].set_title("Mean Image")
ax[0].imshow(mean_img)
ax[1].set_title("Mean Trace")
ax[1].plot(mean_trace)
plt.show()
