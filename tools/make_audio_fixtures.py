"""Reference values from scipy for the Rust audio tests (run with `python3 -I tools/make_audio_fixtures.py`).

The `audio` namespace below is the reference implementation of the lip-sync audio front end: pre-emphasis,
a 800-point STFT, an 80-band mel filter bank and 80x16 frames per video frame.
"""
import json, os
from types import SimpleNamespace
import numpy as np, scipy.signal as sg


def prepare_audio(audio):
	if audio.ndim > 1:
		audio = np.mean(audio, axis = 1)
	audio = audio / np.max(np.abs(audio), axis = 0)
	return sg.lfilter([ 1.0, -0.97 ], [ 1.0 ], audio)


def convert_hertz_to_mel(hertz):
	return 2595 * np.log10(1 + hertz / 700)


def convert_mel_to_hertz(mel):
	return 700 * (10 ** (mel / 2595) - 1)


def create_mel_filter_bank():
	sample_rate, frequency_min, frequency_max, filter_total, bin_total = 16000, 55.0, 7600.0, 80, 800
	bank = np.zeros((filter_total, bin_total // 2 + 1))
	mel_range = np.linspace(convert_hertz_to_mel(frequency_min), convert_hertz_to_mel(frequency_max), filter_total + 2)
	indices = np.floor((bin_total + 1) * convert_mel_to_hertz(mel_range) / sample_rate).astype(np.int16)
	for index in range(filter_total):
		start, end = indices[index], indices[index + 1]
		bank[index, start:end] = sg.windows.triang(end - start)
	return bank


def create_spectrogram(audio):
	spectrogram = sg.stft(audio, nperseg = 800, nfft = 800, noverlap = 600)[2]
	return np.dot(create_mel_filter_bank(), np.abs(spectrogram))


def extract_audio_frames(spectrogram, fps):
	frames, filter_total, step_size = [], 80, 16
	indices = np.arange(0, spectrogram.shape[1], filter_total / fps).astype(np.int16)
	indices = indices[indices >= step_size]
	for index in indices:
		frames.append(spectrogram[:, max(0, index - step_size):index])
	return frames


audio = SimpleNamespace(prepare_audio = prepare_audio, create_mel_filter_bank = create_mel_filter_bank, create_spectrogram = create_spectrogram, extract_audio_frames = extract_audio_frames)

OUT = os.environ.get('FF_AUDIO_FIXTURE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tests', 'fixtures', 'audio.json'))
rng = np.random.default_rng(0)
x = rng.standard_normal(4000)
r = lambda a: np.round(np.asarray(a), 9).tolist()
def split(z): return { 're': r(z.real.T), 'im': r(z.imag.T) }   # [time][freq]

w_sym = sg.windows.hann(64)
x_small = x[:1000]
z_small = sg.stft(x_small, nperseg = 64, noverlap = 48, window = w_sym)[2]
spec = audio.create_spectrogram(audio.prepare_audio(x))
frames = audio.extract_audio_frames(spec, 25.0)

out = {
	'x': r(x),
	'stft_periodic_800': split(sg.stft(x, nperseg = 800, nfft = 800, noverlap = 600)[2]),
	'stft_sym_64': split(z_small),
	'istft_sym_64': r(sg.istft(z_small, nperseg = 64, noverlap = 48, window = w_sym)[1]),
	'resample_down_even': r(sg.resample(x[:960], 320)),
	'resample_down_odd': r(sg.resample(x[:1001], 334)),
	'mel_bank_checks': { 'shape': list(audio.create_mel_filter_bank().shape), 'sum': float(audio.create_mel_filter_bank().sum()), 'row40': r(audio.create_mel_filter_bank()[40]) },
	'prepared': r(audio.prepare_audio(x)),
	'spec': r(spec),
	'frames_total': len(frames),
	'frame_0': r(frames[0]), 'frame_last': r(frames[-1]),
}
json.dump(out, open(OUT, 'w'))
print({ k: (len(v) if isinstance(v, list) else '…') for k, v in out.items() })
