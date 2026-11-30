"""Reference outputs from OpenCV for the Rust resampling parity test (needs numpy + opencv-python; run with `python3 -I`).

    python3 -I tools/make_resample_fixtures.py [output dir]      # default: /tmp/ff-resample
    FF_RESAMPLE_DIR=<dir> cargo test --release resample_parity -- --ignored --nocapture

Every case reproduces a resampling call the pipeline relies on (`site` says which):
raw input/expected arrays go to `<name>.in*.bin` / `<name>.out.bin`, the cases to `manifest.json`.
"""
import json, math, os, sys
import cv2, numpy

out_dir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ff-resample'
os.makedirs(out_dir, exist_ok = True)
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '.assets', 'examples')

photo = cv2.cvtColor(cv2.imread(os.path.join(root, 'source.jpg')), cv2.COLOR_BGR2RGB)     # 1024x1024
capture = cv2.VideoCapture(os.path.join(root, 'target-360p.mp4'))
capture.set(cv2.CAP_PROP_POS_FRAMES, 30)
_, frame = capture.read()
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                                             # 640x338
tall = cv2.resize(frame, (1280, 720), interpolation = cv2.INTER_CUBIC)                     # an HD-sized target (non-multiple sizes below)

cases = []

def dump(name, array):
	array = numpy.ascontiguousarray(array)
	path = os.path.join(out_dir, name + '.bin')
	array.tofile(path)
	h, w = array.shape[:2]
	return { 'file': name + '.bin', 'w': w, 'h': h, 'c': 1 if array.ndim == 2 else array.shape[2], 'dtype': str(array.dtype) }

def add(name, op, site, inputs, expected, **params):
	cases.append({ 'name': name, 'op': op, 'site': site, 'inputs': [ dump(name + '.in%d' % i, a) for i, a in enumerate(inputs) ], 'expected': dump(name + '.out', expected), **params })

def similarity(scale, degrees, centre_in, centre_out):
	# source -> crop: scale + rotation about `centre_in`, landing on `centre_out`
	a, b = scale * math.cos(math.radians(degrees)), scale * math.sin(math.radians(degrees))
	return numpy.array([ [ a, b, centre_out[0] - (a * centre_in[0] + b * centre_in[1]) ], [ -b, a, centre_out[1] - (-b * centre_in[0] + a * centre_in[1]) ] ])

# 1. face crops: cv2.warpAffine(..., BORDER_REPLICATE, flags = INTER_AREA).
#    OpenCV treats INTER_AREA as INTER_LINEAR here; scale < 0.5 is a face more than twice the crop size.
for crop in (128, 256):
	for scale in (1.0, 0.7, 0.5, 0.35, 0.25, 0.15):
		matrix = similarity(scale, 11.0, (520, 480), (crop / 2, crop / 2))
		expected = cv2.warpAffine(photo, matrix, (crop, crop), borderMode = cv2.BORDER_REPLICATE, flags = cv2.INTER_AREA)
		add('crop_%d_s%03d' % (crop, scale * 100), 'warp', 'face crop warp', [ photo ], expected, matrix = matrix.flatten().tolist(), size = [ crop, crop ], border = 'replicate')

# 2. paste back: the crop is warped up with the inverse matrix (float32 frame, default LINEAR, mask without a border mode)
crop_float = (cv2.resize(photo[200:700, 250:750], (256, 256), interpolation = cv2.INTER_AREA).astype(numpy.float32))
mask_float = numpy.zeros((256, 256), dtype = numpy.float32)
cv2.circle(mask_float, (128, 128), 100, 1.0, -1)
mask_float = cv2.GaussianBlur(mask_float, (0, 0), 12)
for scale in (1.0, 2.5, 4.0):
	matrix = cv2.invertAffineTransform(similarity(1 / scale, 8.0, (700, 600), (128, 128)))
	size = (int(256 * scale) + 40, int(256 * scale) + 40)
	add('paste_frame_x%d' % (scale * 10), 'warp', 'paste back (frame)', [ crop_float ], cv2.warpAffine(crop_float, matrix, size, borderMode = cv2.BORDER_REPLICATE), matrix = matrix.flatten().tolist(), size = list(size), border = 'replicate')
	add('paste_mask_x%d' % (scale * 10), 'warp', 'paste back (mask)', [ mask_float ], cv2.warpAffine(mask_float, matrix, size), matrix = matrix.flatten().tolist(), size = list(size), border = 'constant')

# 3. downscale with INTER_AREA: the colour match and the processors' crop preparation
for label, image, sizes in [ ('photo', photo, [ (512, 512), (300, 300), (250, 250), (176, 176), (96, 96), (16, 16), (333, 211) ]), ('hd', tall, [ (250, 250), (486, 486), (16, 16), (640, 360), (853, 480) ]) ]:
	for size in sizes:
		add('area_%s_%dx%d' % (label, *size), 'resize_area', 'colour match step', [ image ], cv2.resize(image, size, interpolation = cv2.INTER_AREA), size = list(size))

# 3b. plain cv2.resize (INTER_LINEAR, no anti-aliasing) is what most call sites use: output scaling, mask and model resizes
for label, image, sizes in [ ('photo', photo, [ (512, 512), (250, 250), (96, 96), (333, 211), (1536, 1536) ]), ('hd', tall, [ (640, 360), (1920, 1080), (300, 700) ]) ]:
	for size in sizes:
		add('linear_%s_%dx%d' % (label, *size), 'resize_linear', 'output scaling / mask and model resizes', [ image ], cv2.resize(image, size), size = list(size))
mask = cv2.GaussianBlur((numpy.random.default_rng(1).random((256, 256)) > 0.6).astype(numpy.float32), (0, 0), 3)
for size in [ (512, 512), (64, 64), (256, 256) ]:
	add('linear_mask_%d' % size[0], 'resize_linear', 'float32 mask resize', [ mask ], cv2.resize(mask, size), size = list(size))

# 3c. INTER_AREA when it cannot area-average: upscaling and mixed directions fall back to bilinear
for size in [ (512, 512), (300, 900) ]:
	add('area_up_%dx%d' % size, 'resize_area', 'INTER_AREA with a larger / mixed target', [ cv2.resize(photo, (256, 256), interpolation = cv2.INTER_AREA) ], cv2.resize(cv2.resize(photo, (256, 256), interpolation = cv2.INTER_AREA), size, interpolation = cv2.INTER_AREA), size = list(size))
add('area_mixed', 'resize_area', 'INTER_AREA, one axis shrinks while the other grows by a non-integer factor (known mismatch, never requested by the app)', [ tall ], cv2.resize(tall, (400, 900), interpolation = cv2.INTER_AREA), size = [ 400, 900 ])
add('area_float', 'resize_area', 'INTER_AREA on float32 (no rounding)', [ (photo.astype(numpy.float32) / 255.0) ], cv2.resize(photo.astype(numpy.float32) / 255.0, (176, 176), interpolation = cv2.INTER_AREA), size = [ 176, 176 ])

# 4. upsample the colour difference with INTER_CUBIC (float32, three channels)
for label, image in [ ('photo', photo), ('hd', tall) ]:
	for small in (16, 96, 176, 250):
		a = cv2.resize(image, (small, small), interpolation = cv2.INTER_AREA).astype(numpy.float32)
		b = cv2.resize(numpy.roll(image, 7, axis = 1), (small, small), interpolation = cv2.INTER_AREA).astype(numpy.float32)
		diff = numpy.subtract(a, b)
		add('cubic_%s_%d' % (label, small), 'resize_cubic', 'colour match step', [ diff ], cv2.resize(diff, image.shape[:2][::-1], interpolation = cv2.INTER_CUBIC), size = list(image.shape[:2][::-1]))

# 5. the whole colour match (reference implementation)
def normalize_resolution(resolution):
	width, height = resolution
	return round(width / 2) * 2, round(height / 2) * 2

def equalize_frame_color(source_vision_frame, target_vision_frame, size):
	source_frame_resize = cv2.resize(source_vision_frame, size, interpolation = cv2.INTER_AREA).astype(numpy.float32)
	target_frame_resize = cv2.resize(target_vision_frame, size, interpolation = cv2.INTER_AREA).astype(numpy.float32)
	color_difference_vision_frame = numpy.subtract(source_frame_resize, target_frame_resize)
	color_difference_vision_frame = cv2.resize(color_difference_vision_frame, target_vision_frame.shape[:2][::-1], interpolation = cv2.INTER_CUBIC)
	target_vision_frame = numpy.add(target_vision_frame, color_difference_vision_frame).clip(0, 255).astype(numpy.uint8)
	return target_vision_frame

def match_frame_color(source_vision_frame, target_vision_frame):
	color_difference_sizes = numpy.linspace(16, target_vision_frame.shape[0], 3, endpoint = False)
	for color_difference_size in color_difference_sizes:
		source_vision_frame = equalize_frame_color(source_vision_frame, target_vision_frame, normalize_resolution((color_difference_size, color_difference_size)))
	return equalize_frame_color(source_vision_frame, target_vision_frame, target_vision_frame.shape[:2][::-1])

warm = numpy.clip(photo.astype(numpy.int32) * [ 1.15, 1.0, 0.8 ] + [ 8, 0, -6 ], 0, 255).astype(numpy.uint8)
for label, target in [ ('256', cv2.resize(photo, (256, 256), interpolation = cv2.INTER_AREA)), ('720p', tall), ('1024', photo) ]:
	source = cv2.resize(warm, target.shape[:2][::-1], interpolation = cv2.INTER_AREA)
	add('match_%s' % label, 'match_frame_color', 'whole colour match', [ source, target ], match_frame_color(source, target))

json.dump(cases, open(os.path.join(out_dir, 'manifest.json'), 'w'))
print(len(cases), 'cases →', out_dir)
