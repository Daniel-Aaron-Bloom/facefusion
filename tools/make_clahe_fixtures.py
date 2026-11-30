"""Reference values from OpenCV for the Rust CLAHE tests (needs numpy + opencv-python; run with `python3 -I`).

    python3 -I tools/make_clahe_fixtures.py
"""
import json, os
import cv2, numpy

rng = numpy.random.default_rng(0)

def dark_plane(h, w):
	# a dim gradient with noise, so tiles have different histograms (and some clip)
	y, x = numpy.mgrid[0:h, 0:w]
	plane = 8 + 25 * (x / max(w - 1, 1)) + 6 * numpy.sin(y / 5.0) + rng.integers(0, 12, size = (h, w))
	plane[: h // 3, : w // 3] = 3 + rng.integers(0, 3, size = (h // 3, w // 3))
	return numpy.clip(plane, 0, 255).astype(numpy.uint8)

def conditional_optimize_contrast(crop_vision_frame):
	# reference implementation: Lab conversion, CLAHE on the lightness channel only when the crop is dark
	crop_vision_frame = cv2.cvtColor(crop_vision_frame, cv2.COLOR_RGB2Lab)
	if numpy.mean(crop_vision_frame[:, :, 0]) < 30:
		crop_vision_frame[:, :, 0] = cv2.createCLAHE(clipLimit = 2).apply(crop_vision_frame[:, :, 0])
	crop_vision_frame = cv2.cvtColor(crop_vision_frame, cv2.COLOR_Lab2RGB)
	return crop_vision_frame

out = { 'planes': [], 'contrast': [], 'lab': {} }
for h, w in [ (64, 64), (45, 61), (48, 60), (64, 45) ]:   # divisible, neither, only rows, only cols
	plane = dark_plane(h, w)
	out['planes'].append({ 'h': h, 'w': w, 'input': plane.flatten().tolist(), 'output': cv2.createCLAHE(clipLimit = 2).apply(plane).flatten().tolist() })

for h, w, dark in [ (64, 64, True), (64, 64, False) ]:
	img = numpy.stack([ dark_plane(h, w) // 3 if dark else 90 + dark_plane(h, w) for _ in range(3) ], axis = 2)
	img[..., 1] = img[..., 1] // 2 + 2          # unequal channels: R and B swapped matters for L
	img[..., 2] = numpy.clip(img[..., 2] * 2 + 1, 0, 255)
	img = img.astype(numpy.uint8)
	out['contrast'].append({ 'h': h, 'w': w, 'input': img.flatten().tolist(), 'output': conditional_optimize_contrast(img.copy()).flatten().tolist(), 'mean_l': float(numpy.mean(cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[:, :, 0])) })

# 8-bit RGB -> Lab on random colours plus a dark ramp, to pin OpenCV's fixed-point conversion
rgb = numpy.concatenate([ rng.integers(0, 256, size = (6000, 3)), rng.integers(0, 40, size = (4000, 3)), numpy.stack([ numpy.arange(256) ] * 3, axis = 1) ]).astype(numpy.uint8)
out['lab'] = { 'rgb': rgb.flatten().tolist(), 'lab': cv2.cvtColor(rgb.reshape(1, -1, 3), cv2.COLOR_RGB2Lab).flatten().tolist() }

json.dump(out, open(os.path.join(os.path.dirname(__file__), '..', 'tests', 'fixtures', 'clahe.json'), 'w'))
print([ (c['h'], c['w'], round(c['mean_l'], 1)) for c in out['contrast'] ])
