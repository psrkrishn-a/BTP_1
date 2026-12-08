"""
Run locally:
    python probe_nsp.py --file data/raw/healthy/1020/vowels/1020-i_h.nsp

Dumps raw header bytes + scans for ASCII chunk tags + tries to locate
sample rate and PCM data offset. Paste FULL output back.
"""
import argparse
import struct

def hexdump(data, n=128):
    lines = []
    for i in range(0, min(len(data), n), 16):
        chunk = data[i:i+16]
        hex_part = " ".join(f"{b:02x}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"  {i:04d}: {hex_part:<48} {ascii_part}")
    return "\n".join(lines)

def find_ascii_tags(data, min_len=3, max_len=5):
    """Find runs of printable ASCII that look like chunk tags."""
    tags = []
    i = 0
    while i < len(data) - 4:
        chunk = data[i:i+4]
        if all(32 <= b < 127 for b in chunk):
            try:
                s = chunk.decode('ascii')
                if s.isalnum() or any(c.isalpha() for c in s):
                    tags.append((i, s))
            except:
                pass
        i += 1
    return tags

def try_int32_candidates(data, search_range=(0, 80)):
    """Scan for int32 LE values in plausible sample-rate range (4000-96000)."""
    candidates = []
    for off in range(search_range[0], min(search_range[1], len(data) - 4)):
        val = struct.unpack_from('<i', data, off)[0]
        if 4000 <= val <= 96000:
            candidates.append((off, val, 'LE'))
        val_be = struct.unpack_from('>i', data, off)[0]
        if 4000 <= val_be <= 96000:
            candidates.append((off, val_be, 'BE'))
    return candidates

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True)
    args = parser.parse_args()

    with open(args.file, 'rb') as f:
        data = f.read()

    print(f"File size: {len(data)} bytes")
    print()
    print("First 128 bytes (hex + ascii):")
    print(hexdump(data, 128))
    print()

    print("Plausible chunk tags found in first 200 bytes:")
    for off, s in find_ascii_tags(data[:200]):
        print(f"  offset {off}: '{s}'")
    print()

    print("Int32 candidates for sample rate (range 4000-96000) in first 80 bytes:")
    for off, val, endian in try_int32_candidates(data, (0, 80)):
        print(f"  offset {off} ({endian}): {val}")
    print()

    # Look for common chunk markers explicitly
    for marker in [b'HEDR', b'SDA_', b'SD_B', b'SDAB', b'NOTE', b'FORM', b'DS16', b'SDpc']:
        idx = data.find(marker)
        print(f"Marker {marker}: found at offset {idx}")
