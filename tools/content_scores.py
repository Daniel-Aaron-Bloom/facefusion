"""Raw content-analyser scores for one image, computed with onnxruntime and OpenCV, independent of the Rust implementation.

    python tools/content_scores.py <image> [models dir]

Compare with `FF_IMAGE=<image> cargo test print_scores -- --ignored --nocapture` (lines starting with SCORE).
Needs numpy, opencv-python and onnxruntime.
"""
import os, sys
import cv2, numpy, onnxruntime

MODELS = {
	'nsfw_1': ((640, 640), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
	'nsfw_2': ((384, 384), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
	'nsfw_3': ((448, 448), (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}

def fit_contain_frame(frame, resolution):
	cw, ch = resolution
	h, w = frame.shape[:2]
	scale = min(ch / h, cw / w)
	nw, nh = int(w * scale), int(h * scale)
	sx, sy = max(0, (cw - nw) // 2), max(0, (ch - nh) // 2)
	ex, ey = max(0, cw - nw - sx), max(0, ch - nh - sy)
	return numpy.pad(cv2.resize(frame, (nw, nh)), ((sy, ey), (sx, ex), (0, 0)))

def prepare(frame, name):
	size, mean, std = MODELS[name]
	f = fit_contain_frame(frame, size)[:, :, ::-1] / 255.0
	f -= mean
	f /= std
	return numpy.expand_dims(f.transpose(2, 0, 1), axis = 0).astype(numpy.float32)

image, models = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', '..', '.assets', 'models')
frame = cv2.imread(image)
for name in MODELS:
	out = onnxruntime.InferenceSession(os.path.join(models, name + '.onnx'), providers = [ 'CPUExecutionProvider' ]).run(None, { 'input': prepare(frame, name) })[0]
	if name == 'nsfw_1':
		score = numpy.max(numpy.amax(out[:, 4:], axis = 1))
	elif name == 'nsfw_2':
		score = out[0][0] - out[0][1]
	else:
		score = (out[0][2] + out[0][3]) - (out[0][0] + out[0][1])
	print('SCORE', name, '%.6f' % score)
