import numpy as np
from PIL import Image

WIDTH = 640
HEIGHT = 480

vals = []

with open("camera_pics/img_pixels.txt") as camera:
    for line in camera:
        row = [int(x.strip().strip(',')) for x in line.split(',') if x.strip()]
        vals.extend(row)

img = np.array(vals, dtype=np.uint8).reshape((HEIGHT, WIDTH))

image = Image.fromarray(img, mode="L")  # grayscale
image.save("camera_pics/output.jpg")