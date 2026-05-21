import struct
import sys
import zlib
from pathlib import Path


TYPES = {
    1: "miINT8",
    2: "miUINT8",
    3: "miINT16",
    4: "miUINT16",
    5: "miINT32",
    6: "miUINT32",
    7: "miSINGLE",
    9: "miDOUBLE",
    12: "miINT64",
    13: "miUINT64",
    14: "miMATRIX",
    15: "miCOMPRESSED",
    16: "miUTF8",
    17: "miUTF16",
    18: "miUTF32",
}

CLASSES = {
    1: "cell",
    2: "struct",
    3: "object",
    4: "char",
    5: "sparse",
    6: "double",
    7: "single",
    8: "int8",
    9: "uint8",
    10: "int16",
    11: "uint16",
    12: "int32",
    13: "uint32",
    14: "int64",
    15: "uint64",
}


def read_element(buf, pos):
    tag = struct.unpack("<I", buf[pos : pos + 4])[0]
    if tag >> 16:
        dtype = tag & 0xFFFF
        nbytes = tag >> 16
        data_start = pos + 4
        next_pos = pos + 8
    else:
        dtype, nbytes = struct.unpack("<II", buf[pos : pos + 8])
        data_start = pos + 8
        next_pos = data_start + nbytes + ((8 - nbytes % 8) % 8)
    return dtype, buf[data_start : data_start + nbytes], next_pos


def parse_matrix(buf):
    pos = 0
    dtype, data, pos = read_element(buf, pos)
    flags = struct.unpack("<II", data[:8])
    class_id = flags[0] & 0xFF
    dtype, data, pos = read_element(buf, pos)
    dims = struct.unpack("<" + "i" * (len(data) // 4), data)
    dtype, data, pos = read_element(buf, pos)
    name = data.decode("utf-8", "replace")
    rest = []
    while pos < len(buf):
        dtype, data, pos = read_element(buf, pos)
        rest.append((TYPES.get(dtype, dtype), len(data), data[:40].hex()))
    return name, CLASSES.get(class_id, class_id), dims, rest


def walk_stream(path, start=128, label="root"):
    raw = Path(path).read_bytes()
    pos = start
    print("STREAM", label, "start", start, "size", len(raw))
    while pos + 8 <= len(raw):
        dtype, data, pos = read_element(raw, pos)
        if dtype == 15:
            data = zlib.decompress(data)
            dtype, data, _ = read_element(data, 0)
        if dtype == 14:
            name, cls, dims, rest = parse_matrix(data)
            print({"name": name, "class": cls, "dims": dims, "payload": rest[:8]})
            if cls == "uint8" and len(rest) == 1:
                pass


def main(path):
    raw = Path(path).read_bytes()
    walk_stream(path, 128, "root")
    pos = 128
    while pos + 8 <= len(raw):
        dtype, data, pos = read_element(raw, pos)
        if dtype == 15:
            data = zlib.decompress(data)
            dtype, data, _ = read_element(data, 0)
        if dtype != 14:
            continue
        name, cls, dims, rest = parse_matrix(data)
        if cls == "uint8":
            p = 0
            # Re-read the matrix to obtain the full uint8 payload.
            _, _, inner_pos = read_element(data, 0)
            _, _, inner_pos = read_element(data, inner_pos)
            _, _, inner_pos = read_element(data, inner_pos)
            dtype2, payload, _ = read_element(data, inner_pos)
            for offset in (0, 4, 128, 132):
                if offset < len(payload):
                    try:
                        print("TRY nested offset", offset, payload[offset : offset + 16].hex())
                        # parse from byte offset within payload as a MAT stream without header
                        walk_buffer(payload, offset, f"nested-{offset}")
                    except Exception as exc:
                        print("nested failed", offset, exc)


def walk_buffer(raw, start=0, label="buffer"):
    pos = start
    print("STREAM", label, "start", start, "size", len(raw))
    count = 0
    while pos + 8 <= len(raw) and count < 20:
        dtype, data, pos = read_element(raw, pos)
        count += 1
        if dtype == 15:
            data = zlib.decompress(data)
            dtype, data, _ = read_element(data, 0)
        print(" element", TYPES.get(dtype, dtype), len(data))
        if dtype == 14:
            name, cls, dims, rest = parse_matrix(data)
            print({"name": name, "class": cls, "dims": dims, "payload": rest[:8]})


if __name__ == "__main__":
    main(sys.argv[1])
