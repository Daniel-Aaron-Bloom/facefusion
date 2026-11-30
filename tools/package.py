"""Pack a release build into an archive with a checksum (standard library only; run with `python3 -I`).

    python3 -I tools/package.py <name> [--target-dir target/release] [--out dist]

`<name>` says which build this is, e.g. `linux-x86_64-cuda`, and ends up in the file name:

    dist/facefusion-<version>-<name>.tar.gz   (.zip for windows-*)
    dist/facefusion-<version>-<name>.<ext>.sha256

The archive holds one folder with the executable, every shared library the build put next to it (the CUDA, TensorRT,
OpenVINO, DirectML ... provider libraries ONNX Runtime loads from the executable's directory), the README and the
license. Unix permissions are normalised so the result does not depend on the machine that built it.
"""
import argparse, hashlib, os, re, sys, tarfile, zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LIBRARY_SUFFIXES = ('.so', '.dll', '.dylib')


def version():
	# the first `version = "..."` of the [package] table (no TOML parser: this has to run on Python 3.8+)
	with open(os.path.join(ROOT, 'Cargo.toml')) as file:
		in_package = False
		for line in file:
			if line.strip().startswith('['):
				in_package = line.strip() == '[package]'
			match = re.match(r'version\s*=\s*"([^"]+)"', line.strip())
			if in_package and match:
				return match.group(1)
	sys.exit('no version in Cargo.toml')


def is_library(file_name):
	# libonnxruntime_providers_cuda.so, libfoo.so.1.2, DirectML.dll, libfoo.dylib
	return file_name.endswith(LIBRARY_SUFFIXES) or any(part == 'so' for part in file_name.split('.')[1:-1] if part)


def collect(target_dir, windows):
	executable = 'facefusion.exe' if windows else 'facefusion'
	executable_path = os.path.join(target_dir, executable)
	if not os.path.isfile(executable_path):
		sys.exit('%s not found: build with `cargo build --release` first' % executable_path)
	files = [ (executable_path, executable, True) ]
	for file_name in sorted(os.listdir(target_dir)):
		path = os.path.join(target_dir, file_name)
		if os.path.isfile(path) and is_library(file_name):
			files.append((path, file_name, False))
	for file_name in ('README.md', 'LICENSE.md'):
		files.append((os.path.join(ROOT, file_name), file_name, False))
	return files


def write_tar(archive_path, folder, files):
	# dereference: cargo links the provider libraries into the target folder (`copy-dylibs`), the archive needs the files
	with tarfile.open(archive_path, 'w:gz', compresslevel = 9, dereference = True) as archive:
		for path, name, executable in files:
			info = archive.gettarinfo(path, arcname = '%s/%s' % (folder, name))
			info.uid = info.gid = 0
			info.uname = info.gname = ''
			info.mtime = 0
			info.mode = 0o755 if executable or '.so' in name or name.endswith('.dylib') else 0o644
			with open(path, 'rb') as file:
				archive.addfile(info, file)


def write_zip(archive_path, folder, files):
	with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel = 9) as archive:
		for path, name, _ in files:
			info = zipfile.ZipInfo('%s/%s' % (folder, name), date_time = (1980, 1, 1, 0, 0, 0))
			info.compress_type = zipfile.ZIP_DEFLATED
			info.external_attr = 0o644 << 16
			with open(path, 'rb') as file:
				archive.writestr(info, file.read())


def sha256(path):
	digest = hashlib.sha256()
	with open(path, 'rb') as file:
		for block in iter(lambda: file.read(1 << 20), b''):
			digest.update(block)
	return digest.hexdigest()


def main():
	parser = argparse.ArgumentParser(description = __doc__.split('\n')[0])
	parser.add_argument('name')
	parser.add_argument('--target-dir', default = os.path.join(ROOT, 'target', 'release'))
	parser.add_argument('--out', default = os.path.join(ROOT, 'dist'))
	args = parser.parse_args()

	windows = args.name.startswith('windows')
	folder = 'facefusion-%s-%s' % (version(), args.name)
	files = collect(args.target_dir, windows)
	os.makedirs(args.out, exist_ok = True)
	archive_path = os.path.join(args.out, folder + ('.zip' if windows else '.tar.gz'))
	(write_zip if windows else write_tar)(archive_path, folder, files)

	checksum_path = archive_path + '.sha256'
	with open(checksum_path, 'w') as file:
		file.write('%s  %s\n' % (sha256(archive_path), os.path.basename(archive_path)))
	print(archive_path, '%.1f MB' % (os.path.getsize(archive_path) / 1048576))
	for _, name, _ in files:
		print('  ', name)


main()
