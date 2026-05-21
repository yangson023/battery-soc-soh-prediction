import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np


TYPES = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}
CLASSES = {1: "cell", 2: "struct", 4: "char", 6: "double", 7: "single", 8: "int8", 9: "uint8", 10: "int16", 11: "uint16", 12: "int32", 13: "uint32", 14: "int64", 15: "uint64"}


def read_el(buf, pos):
    tag = struct.unpack("<I", buf[pos : pos + 4])[0]
    if tag >> 16:
        dt = tag & 0xFFFF
        n = tag >> 16
        return dt, buf[pos + 4 : pos + 4 + n], pos + 8
    dt, n = struct.unpack("<II", buf[pos : pos + 8])
    start = pos + 8
    return dt, buf[start : start + n], start + n + ((8 - n % 8) % 8)


def numeric(dt, data, dims):
    arr = np.frombuffer(data, dtype=np.dtype(TYPES[dt]))
    if dims:
        arr = arr.reshape(tuple(dims), order="F")
    return arr.copy()


def decode_matrix_payload(buf, depth=0):
    pos = 0
    dt, data, pos = read_el(buf, pos)
    flags = struct.unpack("<II", data[:8])
    cls = CLASSES.get(flags[0] & 0xFF, flags[0] & 0xFF)
    dt, data, pos = read_el(buf, pos)
    dims = tuple(struct.unpack("<" + "i" * (len(data) // 4), data))
    dt, data, pos = read_el(buf, pos)
    name = data.decode("utf-8", "replace")
    if cls == "cell":
        vals = []
        while pos < len(buf):
            dt, data, pos = read_el(buf, pos)
            if dt == 14 and data:
                vals.append(decode_matrix_payload(data, depth + 1))
            else:
                vals.append({"kind": "empty", "dtype": dt, "shape": []})
        return {"kind": "cell", "name": name, "shape": dims, "values": vals}
    if cls in {"double", "single", "uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}:
        dt, data, pos = read_el(buf, pos)
        if dt in TYPES:
            arr = numeric(dt, data, dims)
            return {"kind": "numeric", "class": cls, "name": name, "shape": arr.shape, "array": arr}
    if cls == "char":
        dt, data, pos = read_el(buf, pos)
        txt = data.decode("utf-16le" if dt == 17 else "utf-8", "replace").replace("\x00", "")
        return {"kind": "char", "name": name, "shape": dims, "text": txt}
    if cls == "struct" or cls == 17:
        children = []
        while pos < len(buf):
            dt, data, pos = read_el(buf, pos)
            if dt == 14 and data:
                children.append(decode_matrix_payload(data, depth + 1))
            else:
                children.append({"kind": "raw", "dtype": dt, "size": len(data), "head": data[:80].hex()})
        return {"kind": "struct", "class": cls, "name": name, "shape": dims, "children": children}
    children = []
    while pos < len(buf):
        dt, data, pos = read_el(buf, pos)
        if dt == 14 and data:
            children.append(decode_matrix_payload(data, depth + 1))
        else:
            children.append({"kind": "raw", "dtype": dt, "size": len(data), "head": data[:80].hex()})
    return {"kind": "unknown", "class": cls, "name": name, "shape": dims, "children": children}


def top_matrices(raw, start=128):
    pos = start
    out = []
    while pos + 8 <= len(raw):
        dt, data, pos = read_el(raw, pos)
        if dt == 15:
            data = zlib.decompress(data)
            dt, data, _ = read_el(data, 0)
        if dt == 14:
            out.append(decode_matrix_payload(data))
    return out


def compact(obj, depth=0):
    if isinstance(obj, dict):
        d = {k: v for k, v in obj.items() if k != "array"}
        if "array" in obj:
            arr = obj["array"]
            d["min"] = float(np.nanmin(arr)) if arr.size else None
            d["max"] = float(np.nanmax(arr)) if arr.size else None
            d["head"] = arr.reshape(-1, order="F")[:8].tolist()
        if depth > 5:
            d.pop("values", None)
            d.pop("children", None)
        else:
            if "values" in d:
                d["values"] = [compact(v, depth + 1) for v in d["values"][:12]]
            if "children" in d:
                d["children"] = [compact(v, depth + 1) for v in d["children"][:12]]
        return d
    return obj


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes()
    roots = top_matrices(raw)
    for r in roots:
        if r.get("kind") == "numeric" and r.get("class") == "uint8" and r["array"].size > 100:
            payload = bytes(r["array"].reshape(-1, order="F").astype("uint8").tolist())
            print("NESTED")
            for nested in top_matrices(payload, 4):
                print(json.dumps(compact(nested), ensure_ascii=False, default=str)[:20000])
        else:
            print(json.dumps(compact(r), ensure_ascii=False, default=str)[:20000])
