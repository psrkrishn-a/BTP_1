"""
NSP (Kay Elemetrics CSL) audio file reader.

Format (reverse-engineered + verified against Saarbruecken Voice DB files):
  8 bytes  : magic "FORMDS16"
  4 bytes  : int32 LE, total size after this field
  then a sequence of chunks, each:
      4 bytes : ASCII tag
      4 bytes : int32 LE, chunk data size
      N bytes : chunk data (padded to even length per IFF convention)
  Relevant chunks:
      "HEDR" : header. Layout found: 20-byte ASCII date string, then
               int32 LE sample_rate, then int32 LE num_samples.
      "SDA_" : raw PCM data, 16-bit signed little-endian, mono.
"""
import struct
import numpy as np


class NSPParseError(Exception):
    pass


def load_nsp(path, target_sr=None):
    """
    Load an .nsp file.
    Returns (audio: float32 numpy array in [-1, 1], sample_rate: int)
    If target_sr given and differs from native rate, resamples via librosa.
    """
    with open(path, 'rb') as f:
        data = f.read()

    if data[0:8] != b'FORMDS16':
        raise NSPParseError(f"{path}: bad magic {data[0:8]!r}, not an NSP file")

    pos = 12  # skip magic (8) + total-size field (4)
    sample_rate = None
    pcm = None

    while pos + 8 <= len(data):
        tag = data[pos:pos+4]
        size = struct.unpack_from('<i', data, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = chunk_start + size
        if chunk_end > len(data):
            break  # malformed / truncated, stop walking

        if tag == b'HEDR':
            hedr = data[chunk_start:chunk_end]
            if len(hedr) >= 28:
                sample_rate = struct.unpack_from('<i', hedr, 20)[0]
                # num_samples at offset 24 available too, not strictly needed
        elif tag in (b'SDA_', b'SD_B', b'SDAB'):
            pcm_bytes = data[chunk_start:chunk_end]
            pcm = np.frombuffer(pcm_bytes, dtype='<i2')

        pos = chunk_end
        if size % 2 == 1:
            pos += 1  # IFF chunks padded to even length

    if pcm is None:
        raise NSPParseError(f"{path}: no PCM data chunk found")
    if sample_rate is None:
        raise NSPParseError(f"{path}: no sample rate found in header")

    audio = pcm.astype(np.float32) / 32768.0

    if target_sr is not None and target_sr != sample_rate:
        import librosa
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_sr)
        sample_rate = target_sr

    return audio, sample_rate


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True)
    parser.add_argument("--target_sr", type=int, default=None)
    args = parser.parse_args()

    audio, sr = load_nsp(args.file, target_sr=args.target_sr)
    print(f"Loaded OK: {args.file}")
    print(f"  sample_rate: {sr}")
    print(f"  duration: {len(audio)/sr:.3f}s")
    print(f"  n_samples: {len(audio)}")
    print(f"  min/max: {audio.min():.4f} / {audio.max():.4f}")
    print(f"  first 10 samples: {audio[:10]}")
