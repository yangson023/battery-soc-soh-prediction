from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import zlib
from dataclasses import dataclass
from datetime import datetime
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pandas as pd


DEFAULT_FILES = [
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\NASA_Battery_Dataset\B0005.mat",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\NASA_Battery_Dataset\B0006.mat",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\NASA_Battery_Dataset\B0007.mat",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\NASA_Battery_Dataset\B0018.mat",
    r"C:\Users\Lenovo\Downloads\COS_0.1A_Charge.mat",
    r"C:\Users\Lenovo\Downloads\COS_0.1A_Discharge.mat",
    r"C:\Users\Lenovo\Downloads\COS_0.05A_Charge.mat",
    r"C:\Users\Lenovo\Downloads\COS_0.05A_Discharge.mat",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_0SOC_MAX.xlsx",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\OE-LFP10Ah-20SOC.xlsx",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\OE-LFP10Ah-40SOC-cell7.xlsx",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\OE-LFP10Ah-60SOC.xlsx",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_60SOC_cell1_MAX.xlsx",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\OE-LFP10Ah-100SOC-cell1.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_50SOC_cell1_MAX.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_50SOC_cell2.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_80SOC__cell1_MAX_2.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_80SOC__cell2_MAX_2.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15Ah_100SOC_MAX.xlsx",
    r"C:\Users\Lenovo\Downloads\Mechanically Induced Thermal Runaway for Li-ion Batteries\excel\LFP_15000mAh_10SOC_max.xlsx",
]

FEATURES = ["time_s", "current_a", "voltage_v", "temperature_c", "charge_ah"]
PHYSICAL_ENHANCED_FEATURES = [
    "dv_dt_v_per_s",
    "di_dt_a_per_s",
    "dt_dt_c_per_s",
    "dq_dv_ah_per_v",
    "abs_current_a",
    "abs_power_w",
]
ROOT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT_DIR / "processed_data"
MODEL_DIR = ROOT_DIR / "models"
REFERENCE_LABEL_DIR = ROOT_DIR / "reference_labels"
PAIR_DATA_FILES = [
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\finaldata_6and8.mat",
    r"C:\Users\Lenovo\Desktop\battery_dataset_collection\finaldata_4.mat",
]


def default_test_files() -> list[str]:
    existing = [p for p in DEFAULT_FILES if Path(p).exists()]
    if existing:
        return existing
    candidates = []
    for pattern in ("lfp_mvp_*/*.xlsx", "lfp_mvp_*/*.csv", "lfp_mvp_*/*.mat"):
        candidates.extend(ROOT_DIR.glob(pattern))
    lfp_first = sorted(candidates, key=lambda p: ("LFP" not in p.name.upper(), p.name))
    return [str(p) for p in lfp_first[:6]]


@dataclass
class BatteryRecord:
    name: str
    data: pd.DataFrame
    soc: float | None
    soh: float | None
    capacity_ah: float | None
    soc_source: str = "unavailable"
    soh_source: str = "unavailable"


NASA_FILES = {"B0005.mat", "B0006.mat", "B0007.mat", "B0018.mat"}


class NumpyLSTMRegressor:
    """A compact many-to-one LSTM regressor for MVP-sized battery traces."""

    def __init__(self, input_dim: int, hidden_dim: int = 16, output_dim: int = 2, seed: int = 7):
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(input_dim + hidden_dim)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.W = rng.normal(0, scale, size=(input_dim + hidden_dim, 4 * hidden_dim))
        self.b = np.zeros(4 * hidden_dim)
        self.Wy = rng.normal(0, 0.1, size=(hidden_dim, output_dim))
        self.by = np.zeros(output_dim)

    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        h = np.zeros((x.shape[0], self.hidden_dim))
        c = np.zeros((x.shape[0], self.hidden_dim))
        cache: list[dict[str, np.ndarray]] = []
        for t in range(x.shape[1]):
            z = np.concatenate([x[:, t, :], h], axis=1)
            gates = z @ self.W + self.b
            i = self.sigmoid(gates[:, : self.hidden_dim])
            f = self.sigmoid(gates[:, self.hidden_dim : 2 * self.hidden_dim])
            o = self.sigmoid(gates[:, 2 * self.hidden_dim : 3 * self.hidden_dim])
            g = np.tanh(gates[:, 3 * self.hidden_dim :])
            c_prev = c
            c = f * c_prev + i * g
            h_prev = h
            h = o * np.tanh(c)
            cache.append({"z": z, "i": i, "f": f, "o": o, "g": g, "c": c, "c_prev": c_prev, "h_prev": h_prev})
        return h @ self.Wy + self.by, cache

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 90, lr: float = 0.015, batch_size: int = 32) -> list[float]:
        losses: list[float] = []
        n = x.shape[0]
        rng = np.random.default_rng(11)
        for _ in range(epochs):
            order = rng.permutation(n)
            epoch_losses = []
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                xb, yb = x[idx], y[idx]
                pred, cache = self.forward(xb)
                err = pred - yb
                epoch_losses.append(float(np.mean(err**2)))
                dy = (2.0 / yb.shape[0]) * err
                dWy = cache[-1]["c"] * 0.0
                # Last hidden state is recoverable from output layer gradient path.
                h_last = np.zeros((yb.shape[0], self.hidden_dim))
                if cache:
                    h_last = cache[-1]["o"] * np.tanh(cache[-1]["c"])
                dWy = h_last.T @ dy
                dby = dy.sum(axis=0)
                dh = dy @ self.Wy.T
                dc_next = np.zeros_like(dh)
                dW = np.zeros_like(self.W)
                db = np.zeros_like(self.b)
                for t in range(len(cache) - 1, -1, -1):
                    item = cache[t]
                    c_t = item["c"]
                    tanh_c = np.tanh(c_t)
                    do = dh * tanh_c
                    dc = dh * item["o"] * (1 - tanh_c**2) + dc_next
                    df = dc * item["c_prev"]
                    di = dc * item["g"]
                    dg = dc * item["i"]
                    dc_next = dc * item["f"]
                    di_raw = di * item["i"] * (1 - item["i"])
                    df_raw = df * item["f"] * (1 - item["f"])
                    do_raw = do * item["o"] * (1 - item["o"])
                    dg_raw = dg * (1 - item["g"] ** 2)
                    dgates = np.concatenate([di_raw, df_raw, do_raw, dg_raw], axis=1)
                    dW += item["z"].T @ dgates
                    db += dgates.sum(axis=0)
                    dz = dgates @ self.W.T
                    dh = dz[:, self.input_dim :]
                for grad in (dW, db, dWy, dby):
                    np.clip(grad, -1.0, 1.0, out=grad)
                self.W -= lr * dW
                self.b -= lr * db
                self.Wy -= lr * dWy
                self.by -= lr * dby
            losses.append(float(np.mean(epoch_losses)))
        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]


class NumpyTransformerRegressor:
    """A small Transformer-style encoder with a closed-form regression head."""

    def __init__(self, input_dim: int, model_dim: int = 24, heads: int = 3, output_dim: int = 2, seed: int = 23):
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.model_dim = model_dim
        self.heads = heads
        self.head_dim = model_dim // heads
        self.output_dim = output_dim
        scale = 1.0 / math.sqrt(max(1, input_dim))
        self.W_in = rng.normal(0, scale, size=(input_dim, model_dim))
        self.b_in = rng.normal(0, 0.02, size=(model_dim,))
        self.Wq = rng.normal(0, 1 / math.sqrt(model_dim), size=(heads, model_dim, self.head_dim))
        self.Wk = rng.normal(0, 1 / math.sqrt(model_dim), size=(heads, model_dim, self.head_dim))
        self.Wv = rng.normal(0, 1 / math.sqrt(model_dim), size=(heads, model_dim, self.head_dim))
        self.Wo = rng.normal(0, 1 / math.sqrt(model_dim), size=(heads * self.head_dim, model_dim))
        self.Wff1 = rng.normal(0, 1 / math.sqrt(model_dim), size=(model_dim, model_dim * 2))
        self.bff1 = np.zeros(model_dim * 2)
        self.Wff2 = rng.normal(0, 1 / math.sqrt(model_dim * 2), size=(model_dim * 2, model_dim))
        self.bff2 = np.zeros(model_dim)
        self.head_coef: np.ndarray | None = None

    @staticmethod
    def positional_encoding(length: int, dim: int) -> np.ndarray:
        pos = np.arange(length)[:, None]
        div = np.exp(np.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = np.zeros((length, dim))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe

    @staticmethod
    def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + eps)

    @staticmethod
    def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp = np.exp(np.clip(shifted, -40, 40))
        return exp / np.sum(exp, axis=axis, keepdims=True)

    def encode_sequence(self, x: np.ndarray) -> np.ndarray:
        h = x @ self.W_in + self.b_in
        h = h + self.positional_encoding(h.shape[1], self.model_dim)[None, :, :]
        head_outputs = []
        for i in range(self.heads):
            q = h @ self.Wq[i]
            k = h @ self.Wk[i]
            v = h @ self.Wv[i]
            scores = q @ np.swapaxes(k, 1, 2) / math.sqrt(self.head_dim)
            weights = self.softmax(scores, axis=-1)
            head_outputs.append(weights @ v)
        attn = np.concatenate(head_outputs, axis=-1) @ self.Wo
        h = self.layer_norm(h + attn)
        ff = np.maximum(0, h @ self.Wff1 + self.bff1) @ self.Wff2 + self.bff2
        h = self.layer_norm(h + ff)
        mean_pool = h.mean(axis=1)
        last_token = h[:, -1, :]
        max_pool = h.max(axis=1)
        return np.concatenate([mean_pool, last_token, max_pool], axis=1)

    def fit(self, x: np.ndarray, y: np.ndarray, ridge: float = 0.08) -> float:
        features = self.encode_sequence(x)
        design = np.concatenate([features, np.ones((features.shape[0], 1))], axis=1)
        reg = ridge * np.eye(design.shape[1])
        reg[-1, -1] = ridge * 0.01
        self.head_coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
        pred = design @ self.head_coef
        return float(np.mean((pred - y) ** 2))

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.head_coef is None:
            raise ValueError("Transformer model has not been trained.")
        features = self.encode_sequence(x)
        design = np.concatenate([features, np.ones((features.shape[0], 1))], axis=1)
        return design @ self.head_coef


def infer_soc(name: str) -> float | None:
    match = re.search(r"(\d{1,3})\s*S[O0]C", name, flags=re.IGNORECASE)
    if not match:
        return None
    return float(np.clip(float(match.group(1)), 0, 100))


def infer_capacity_ah(name: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*mAh", name, flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) / 1000.0
    match = re.search(r"(\d+(?:\.\d+)?)\s*Ah", name, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def infer_soh(name: str, capacity_ah: float | None) -> float | None:
    if capacity_ah is None:
        return 100.0 if infer_soc(name) is not None else None
    return float(np.clip(capacity_ah / 15.0 * 100.0, 60, 110))


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [str(c).strip() for c in df.columns]
    lower = [c.lower() for c in cols]

    def find_col(*tokens: str) -> str | None:
        for col, low in zip(cols, lower):
            if all(token in low for token in tokens):
                return col
        return None

    def exact_col(*names: str) -> str | None:
        wanted = {name.lower() for name in names}
        for col, low in zip(cols, lower):
            if low in wanted:
                return col
        return None

    time_col = find_col("reltime") or find_col("time")
    current_col = find_col("current") or find_col("curr") or find_col("load")
    voltage_col = find_col("voltage") or find_col("volt") or exact_col("v")
    temp_col = find_col("[c]") or find_col("temp") or find_col("function") or find_col("max")
    charge_col = find_col("capacity") or find_col("charge") or exact_col("q")
    soc_col = exact_col("soc", "soc_%", "soc_pct") or find_col("soc")
    soh_col = exact_col("soh", "soh_%", "soh_pct") or find_col("soh")
    mapped = {
        "time_s": time_col,
        "current_a": current_col,
        "voltage_v": voltage_col,
        "temperature_c": temp_col,
        "charge_ah": charge_col,
    }
    cleaned = pd.DataFrame()
    for out_col, src_col in mapped.items():
        if src_col is None:
            if out_col == "time_s":
                cleaned[out_col] = np.arange(len(df), dtype=float)
            elif out_col == "temperature_c":
                cleaned[out_col] = 25.0
            else:
                cleaned[out_col] = 0.0
        else:
            cleaned[out_col] = pd.to_numeric(df[src_col], errors="coerce")
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    cleaned = cleaned.interpolate(limit_direction="both").fillna(0)
    if current_col is None and charge_col is not None and len(cleaned) > 1:
        dt = np.gradient(cleaned["time_s"].to_numpy(dtype=float))
        dt[np.abs(dt) < 1e-9] = 1.0
        cleaned["current_a"] = np.gradient(cleaned["charge_ah"].to_numpy(dtype=float)) / dt * 3600.0
    ordered = list(FEATURES)
    if soc_col is not None:
        cleaned["soc_raw_pct"] = pd.to_numeric(df[soc_col], errors="coerce").interpolate(limit_direction="both")
        ordered.append("soc_raw_pct")
    if soh_col is not None:
        cleaned["soh_raw_pct"] = pd.to_numeric(df[soh_col], errors="coerce").interpolate(limit_direction="both")
        ordered.append("soh_raw_pct")
    return cleaned[ordered]


MAT_NUMERIC_DTYPES = {
    1: "i1",
    2: "u1",
    3: "<i2",
    4: "<u2",
    5: "<i4",
    6: "<u4",
    7: "<f4",
    9: "<f8",
    12: "<i8",
    13: "<u8",
}
MAT_CLASSES = {
    1: "cell",
    2: "struct",
    4: "char",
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


def read_mat_element(buf: bytes, pos: int) -> tuple[int, bytes, int]:
    tag = struct.unpack("<I", buf[pos : pos + 4])[0]
    if tag >> 16:
        dtype = tag & 0xFFFF
        nbytes = tag >> 16
        return dtype, buf[pos + 4 : pos + 4 + nbytes], pos + 8
    dtype, nbytes = struct.unpack("<II", buf[pos : pos + 8])
    start = pos + 8
    return dtype, buf[start : start + nbytes], start + nbytes + ((8 - nbytes % 8) % 8)


def decode_mat_matrix(buf: bytes) -> dict[str, Any]:
    pos = 0
    _, data, pos = read_mat_element(buf, pos)
    class_id = struct.unpack("<I", data[:4])[0] & 0xFF
    mat_class = MAT_CLASSES.get(class_id, str(class_id))
    _, data, pos = read_mat_element(buf, pos)
    dims = tuple(struct.unpack("<" + "i" * (len(data) // 4), data))
    _, data, pos = read_mat_element(buf, pos)
    name = data.decode("utf-8", "replace")
    if mat_class == "cell":
        values = []
        while pos < len(buf):
            dtype, data, pos = read_mat_element(buf, pos)
            values.append(decode_mat_matrix(data) if dtype == 14 and data else {"kind": "empty"})
        return {"kind": "cell", "name": name, "shape": dims, "values": values}
    if mat_class == "char":
        dtype, data, pos = read_mat_element(buf, pos)
        text = data.decode("utf-16le" if dtype == 17 else "utf-8", "replace").replace("\x00", "")
        return {"kind": "char", "name": name, "shape": dims, "text": text}
    if mat_class in {"double", "single", "uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}:
        dtype, data, pos = read_mat_element(buf, pos)
        if dtype in MAT_NUMERIC_DTYPES:
            arr = np.frombuffer(data, dtype=np.dtype(MAT_NUMERIC_DTYPES[dtype]))
            if dims:
                arr = arr.reshape(dims, order="F")
            return {"kind": "numeric", "class": mat_class, "name": name, "shape": dims, "array": arr.copy()}
    children = []
    while pos < len(buf):
        dtype, data, pos = read_mat_element(buf, pos)
        children.append(decode_mat_matrix(data) if dtype == 14 and data else {"kind": "raw", "dtype": dtype, "data": data})
    return {"kind": "struct", "class": mat_class, "name": name, "shape": dims, "children": children}


def mat_top_matrices(raw: bytes, start: int = 128) -> list[dict[str, Any]]:
    pos = start
    matrices: list[dict[str, Any]] = []
    while pos + 8 <= len(raw):
        dtype, data, pos = read_mat_element(raw, pos)
        if dtype == 15:
            data = zlib.decompress(data)
            dtype, data, _ = read_mat_element(data, 0)
        if dtype == 14 and data:
            matrices.append(decode_mat_matrix(data))
    return matrices


def find_table_cell(obj: dict[str, Any]) -> dict[str, Any] | None:
    if obj.get("kind") == "cell":
        values = obj.get("values", [])
        if len(values) >= 8:
            data_cell = values[2]
            names_cell = values[7]
            if data_cell.get("kind") == "cell" and names_cell.get("kind") == "cell":
                return obj
    for key in ("values", "children"):
        for child in obj.get(key, []):
            if isinstance(child, dict):
                found = find_table_cell(child)
                if found is not None:
                    return found
    return None


def read_mat_table(path: str) -> pd.DataFrame:
    raw = Path(path).read_bytes()
    roots = mat_top_matrices(raw)
    search_roots = list(roots)
    for root in roots:
        if root.get("kind") == "numeric" and root.get("class") == "uint8" and root["array"].size > 100:
            payload = bytes(root["array"].reshape(-1, order="F").astype("uint8").tolist())
            for offset in (0, 8, 16, 64, 128, 136, 144):
                try:
                    search_roots.extend(mat_top_matrices(payload, offset))
                except Exception:
                    continue
    table = None
    for root in search_roots:
        table = find_table_cell(root)
        if table is not None:
            break
    if table is None:
        named_arrays: dict[str, np.ndarray] = {}
        for root in search_roots:
            collect_named_numeric_arrays(root, named_arrays)
        named_arrays = {name: arr.reshape(-1) for name, arr in named_arrays.items() if arr.size >= 10}
        if named_arrays:
            return normalize_columns(pd.DataFrame(named_arrays))
        numeric_arrays: list[np.ndarray] = []
        for root in search_roots:
            collect_numeric_arrays(root, numeric_arrays)
        usable_arrays = [arr.reshape(-1) for arr in numeric_arrays if arr.size >= 10]
        if not usable_arrays:
            raise ValueError("MAT file does not contain a readable numeric table.")
        data = {f"x{i + 1}": arr for i, arr in enumerate(usable_arrays[:5])}
        return normalize_columns(pd.DataFrame(data))
    data_values = table["values"][2]["values"]
    name_values = table["values"][7]["values"]
    names = [item.get("text", f"x{i + 1}") for i, item in enumerate(name_values)]
    columns: dict[str, np.ndarray] = {}
    for i, item in enumerate(data_values):
        if item.get("kind") == "numeric":
            name = names[i] if i < len(names) and names[i] else f"x{i + 1}"
            columns[name] = item["array"].reshape(-1, order="F")
    if not columns:
        raise ValueError("MAT table has no numeric columns.")
    return normalize_columns(pd.DataFrame(columns))


def collect_numeric_arrays(obj: dict[str, Any], out: list[np.ndarray]) -> None:
    if obj.get("kind") == "numeric":
        out.append(obj["array"])
    for key in ("values", "children"):
        for child in obj.get(key, []):
            if isinstance(child, dict):
                collect_numeric_arrays(child, out)


def collect_named_numeric_arrays(obj: dict[str, Any], out: dict[str, np.ndarray]) -> None:
    if obj.get("kind") == "numeric" and obj.get("name"):
        out[str(obj["name"])] = obj["array"]
    for key in ("values", "children"):
        for child in obj.get(key, []):
            if isinstance(child, dict):
                collect_named_numeric_arrays(child, out)


def struct_field_names(obj: dict[str, Any]) -> list[str]:
    for child in obj.get("children", []):
        if child.get("kind") == "raw" and child.get("dtype") == 1:
            raw = child.get("data", b"")
            return [part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part]
    return []


def struct_entries(obj: dict[str, Any]) -> list[dict[str, Any]]:
    names = struct_field_names(obj)
    if not names:
        return []
    values = [child for child in obj.get("children", [])[2:]]
    nfields = len(names)
    if nfields == 0:
        return []
    entries = []
    for start in range(0, len(values), nfields):
        chunk = values[start : start + nfields]
        if len(chunk) == nfields:
            entries.append(dict(zip(names, chunk)))
    return entries


def find_struct_by_name(obj: dict[str, Any], name: str) -> dict[str, Any] | None:
    if obj.get("kind") == "struct" and obj.get("name") == name:
        return obj
    for key in ("values", "children"):
        for child in obj.get(key, []):
            if isinstance(child, dict):
                found = find_struct_by_name(child, name)
                if found is not None:
                    return found
    return None


def numeric_array(item: dict[str, Any] | None) -> np.ndarray | None:
    if isinstance(item, dict) and item.get("kind") == "numeric":
        return item["array"].reshape(-1, order="F").astype(float)
    return None


def text_value(item: dict[str, Any] | None) -> str:
    if isinstance(item, dict) and item.get("kind") == "char":
        return str(item.get("text", ""))
    return ""


def lfp_relevant_slice(voltage: np.ndarray) -> tuple[np.ndarray, float]:
    if voltage.size == 0:
        return np.array([], dtype=bool), 0.0
    # LFP cells spend useful SOC-estimation time around the flat 3.0-3.45 V plateau.
    mask = (voltage >= 2.65) & (voltage <= 3.65)
    plateau = (voltage >= 3.0) & (voltage <= 3.45)
    score = float(np.mean(plateau)) if voltage.size else 0.0
    return mask, score


def nasa_records_from_mat(path: str) -> list[BatteryRecord]:
    raw = Path(path).read_bytes()
    roots = mat_top_matrices(raw)
    stem = Path(path).stem
    root = find_struct_by_name({"kind": "root", "children": roots}, stem)
    if root is None:
        return []
    root_entries = struct_entries(root)
    cycle_struct = None
    for entry in root_entries:
        if "cycle" in entry:
            cycle_struct = entry["cycle"]
            break
    if cycle_struct is None:
        for child in root.get("children", []):
            if isinstance(child, dict) and child.get("kind") == "struct":
                cycle_struct = child
                break
    if cycle_struct is None:
        return []
    records: list[BatteryRecord] = []
    nominal_capacity = 2.0
    discharge_count = 0
    for cycle_index, cycle in enumerate(struct_entries(cycle_struct), start=1):
        mode = text_value(cycle.get("type")).lower()
        if mode not in {"discharge", "charge"}:
            continue
        data_struct = cycle.get("data")
        if not isinstance(data_struct, dict):
            continue
        data_entries = struct_entries(data_struct)
        if not data_entries:
            continue
        data = data_entries[0]
        voltage = numeric_array(data.get("Voltage_measured"))
        current = numeric_array(data.get("Current_measured"))
        temp = numeric_array(data.get("Temperature_measured"))
        time = numeric_array(data.get("Time"))
        capacity_arr = numeric_array(data.get("Capacity"))
        if voltage is None or current is None or time is None or len(voltage) < 28:
            continue
        mask, lfp_score = lfp_relevant_slice(voltage)
        if mode == "charge":
            # NASA charge cycles are mostly 4.2 V chemistry behavior; keep only strong LFP-like cases.
            if lfp_score < 0.55:
                continue
        else:
            if np.sum(mask) < 28:
                continue
        if mode == "discharge":
            discharge_count += 1
        idx = np.where(mask)[0] if np.sum(mask) >= 28 else np.arange(len(voltage))
        voltage = voltage[idx]
        current = current[idx]
        time = time[idx] - float(time[idx][0])
        temp = temp[idx] if temp is not None and len(temp) >= np.max(idx) + 1 else np.full_like(voltage, 25.0)
        q = np.abs(np.cumsum(np.gradient(time) * current) / 3600.0)
        if q.max() - q.min() < 1e-9:
            q = np.linspace(0, float(capacity_arr[0]) if capacity_arr is not None and len(capacity_arr) else nominal_capacity, len(voltage))
        df = pd.DataFrame(
            {
                "time_s": time,
                "current_a": current,
                "voltage_v": voltage,
                "temperature_c": temp,
                "charge_ah": q,
            }
        )
        df.attrs["operation_mode"] = mode
        capacity = float(capacity_arr[0]) if capacity_arr is not None and len(capacity_arr) else nominal_capacity
        soh = float(np.clip(capacity / nominal_capacity * 100.0, 0, 120)) if mode == "discharge" else None
        name = f"{stem}_{mode}_cycle{cycle_index:03d}"
        records.append(
            BatteryRecord(
                name,
                df,
                None,
                soh,
                nominal_capacity,
                "physics_proxy",
                "capacity_proxy" if soh is not None else "unavailable",
            )
        )
    if len(records) <= 32:
        return records
    sample_idx = sorted(set(np.linspace(0, len(records) - 1, 32).astype(int).tolist()))
    return [records[i] for i in sample_idx]


def enrich_from_filename(data: pd.DataFrame, name: str) -> pd.DataFrame:
    enriched = data.copy()
    lower_name = name.lower()
    if "discharge" in lower_name:
        enriched.attrs["operation_mode"] = "discharge"
    elif "charge" in lower_name:
        enriched.attrs["operation_mode"] = "charge"
    current_span = float(enriched["current_a"].max() - enriched["current_a"].min()) if len(enriched) else 0.0
    amp_match = re.search(r"(\d+(?:\.\d+)?)A", name, flags=re.IGNORECASE)
    if current_span < 1e-9 and amp_match:
        amp = float(amp_match.group(1))
        direction = -1.0 if enriched.attrs.get("operation_mode") == "discharge" else 1.0
        enriched["current_a"] = direction * amp
    return enriched


def read_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return normalize_columns(pd.read_csv(path))
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        xls = pd.ExcelFile(path)
        best: pd.DataFrame | None = None
        for sheet in xls.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet)
            cleaned = normalize_columns(df)
            if best is None or len(cleaned) > len(best):
                best = cleaned
        if best is None:
            raise ValueError("Excel 文件中没有可读取的工作表")
        return best
    if suffix == ".mat":
        return read_mat_table(path)
    raise ValueError(f"暂不支持的文件类型：{suffix}")


def load_records(paths: list[str]) -> list[BatteryRecord]:
    records: list[BatteryRecord] = []
    for path in paths:
        if Path(path).name in NASA_FILES:
            nasa_records = nasa_records_from_mat(path)
            if nasa_records:
                records.extend(nasa_records)
                continue
        data = read_table(path)
        name = Path(path).name
        data = enrich_from_filename(data, name)
        capacity = infer_capacity_ah(name)
        soc = infer_soc(name)
        data = add_physical_quantities(data, capacity)
        if soc is not None and "soc_raw_pct" not in data:
            data["soc_estimated_pct"] = soc
        soc_source = "row_label" if "soc_raw_pct" in data else ("filename_label" if soc is not None else "physics_proxy")
        if "soh_raw_pct" in data:
            soh = float(data["soh_raw_pct"].mean())
            soh_source = "row_label"
        else:
            soh = infer_soh(name, capacity)
            if soh is None:
                soh = estimate_soh_from_charge(data, capacity)
            soh_source = "capacity_proxy" if soh is not None else "unavailable"
        records.append(BatteryRecord(name, data, soc, soh, capacity, soc_source, soh_source))
    return records


def summarize_record(record: BatteryRecord) -> dict[str, Any]:
    data = record.data
    return {
        "name": record.name,
        "rows": int(len(data)),
        "soc_label": record.soc,
        "soh_label": record.soh,
        "soc_source": record.soc_source,
        "soh_source": record.soh_source,
        "capacity_ah": record.capacity_ah,
        "voltage_min": float(data["voltage_v"].min()),
        "voltage_max": float(data["voltage_v"].max()),
        "temp_min": float(data["temperature_c"].min()),
        "temp_max": float(data["temperature_c"].max()),
        "current_min": float(data["current_a"].min()),
        "current_max": float(data["current_a"].max()),
        "charge_min": float(data["charge_ah"].min()),
        "charge_max": float(data["charge_ah"].max()),
        "soc_estimated_start": float(data["soc_estimated_pct"].iloc[0]) if "soc_estimated_pct" in data and len(data) else None,
        "soc_estimated_end": float(data["soc_estimated_pct"].iloc[-1]) if "soc_estimated_pct" in data and len(data) else None,
        "usable_capacity_ah": float(data["usable_capacity_ah"].max()) if "usable_capacity_ah" in data and len(data) else None,
    }


def charge_based_soc_series(data: pd.DataFrame) -> np.ndarray | None:
    if "soc_estimated_pct" in data:
        return data["soc_estimated_pct"].to_numpy(dtype=float)
    q = data["charge_ah"].to_numpy(dtype=float)
    v = data["voltage_v"].to_numpy(dtype=float)
    q_span = float(np.nanmax(q) - np.nanmin(q)) if len(q) else 0.0
    if len(q) < 3 or q_span < 1e-9:
        return None
    normalized = (q - np.nanmin(q)) / q_span * 100.0
    corr = np.corrcoef(q, v)[0, 1] if np.nanstd(v) > 1e-9 and np.nanstd(q) > 1e-9 else 0.0
    current_mean = float(np.nanmean(data["current_a"].to_numpy(dtype=float))) if "current_a" in data else 0.0
    mode = data.attrs.get("operation_mode")
    if mode == "charge":
        soc = normalized
    elif mode == "discharge":
        soc = 100.0 - normalized
    elif abs(corr) > 1e-9:
        soc = normalized if corr >= 0 else 100.0 - normalized
    else:
        soc = 100.0 - normalized if current_mean < 0 else normalized
    return np.clip(soc, 0, 100)


def estimate_soh_from_charge(data: pd.DataFrame, capacity_ah: float | None) -> float | None:
    q = data["charge_ah"].to_numpy(dtype=float)
    q_span = float(np.nanmax(q) - np.nanmin(q)) if len(q) else 0.0
    if q_span < 1e-9:
        return None
    if capacity_ah and capacity_ah > 0:
        return float(np.clip(q_span / capacity_ah * 100.0, 0, 120))
    return 100.0


def infer_operation_mode(data: pd.DataFrame) -> str:
    mode = data.attrs.get("operation_mode")
    if mode in {"charge", "discharge", "rest"}:
        return str(mode)
    current = data["current_a"].to_numpy(dtype=float)
    if len(current) == 0 or float(np.nanmax(np.abs(current))) < 1e-9:
        return "rest"
    mean_current = float(np.nanmean(current))
    return "discharge" if mean_current < 0 else "charge"


def lfp_voltage_soc(voltage: np.ndarray) -> np.ndarray:
    # Conservative LFP OCV lookup. It is a helper when no direct SOC exists,
    # not a replacement for coulomb counting on full charge/discharge traces.
    v_points = np.array([2.50, 2.80, 3.00, 3.15, 3.23, 3.28, 3.32, 3.38, 3.45, 3.60])
    soc_points = np.array([0, 3, 8, 18, 35, 50, 65, 82, 96, 100], dtype=float)
    return np.interp(np.clip(voltage, v_points[0], v_points[-1]), v_points, soc_points)


def safe_dt_seconds(time_s: np.ndarray) -> np.ndarray:
    if len(time_s) <= 1:
        return np.ones_like(time_s, dtype=float)
    dt = np.gradient(time_s.astype(float))
    positive = dt[np.isfinite(dt) & (dt > 1e-9)]
    fallback = float(np.median(positive)) if len(positive) else 1.0
    dt[~np.isfinite(dt) | (np.abs(dt) < 1e-9)] = fallback
    return np.abs(dt)


def add_physical_quantities(data: pd.DataFrame, capacity_ah: float | None = None) -> pd.DataFrame:
    df = data.copy()
    df.attrs.update(data.attrs)
    time_s = df["time_s"].to_numpy(dtype=float)
    current = df["current_a"].to_numpy(dtype=float)
    voltage = df["voltage_v"].to_numpy(dtype=float)
    charge = df["charge_ah"].to_numpy(dtype=float)
    dt = safe_dt_seconds(time_s)
    mode = infer_operation_mode(df)

    current_integral_ah = np.cumsum(current * dt / 3600.0)
    abs_integral_ah = np.cumsum(np.abs(current) * dt / 3600.0)
    q_span = float(np.nanmax(charge) - np.nanmin(charge)) if len(charge) else 0.0
    integrated_span = float(np.nanmax(abs_integral_ah) - np.nanmin(abs_integral_ah)) if len(abs_integral_ah) else 0.0
    nominal_capacity = capacity_ah or (q_span if q_span > 1e-9 else integrated_span)
    if not nominal_capacity or nominal_capacity < 1e-9:
        nominal_capacity = 1.0

    if q_span > 1e-9:
        q_norm = (charge - np.nanmin(charge)) / q_span * 100.0
        soc_coulomb = 100.0 - q_norm if mode == "discharge" else q_norm
        usable_capacity_ah = q_span
    elif integrated_span > 1e-9:
        q_norm = (abs_integral_ah - np.nanmin(abs_integral_ah)) / integrated_span * 100.0
        soc_coulomb = 100.0 - q_norm if mode == "discharge" else q_norm
        usable_capacity_ah = integrated_span
        df["charge_ah"] = abs_integral_ah
    else:
        soc_coulomb = np.full(len(df), np.nan)
        usable_capacity_ah = 0.0

    soc_voltage = lfp_voltage_soc(voltage) if np.nanmax(voltage) > 1e-9 else np.full(len(df), np.nan)
    if "soc_raw_pct" in df:
        soc_est = df["soc_raw_pct"].to_numpy(dtype=float)
    elif np.isfinite(soc_coulomb).any() and np.isfinite(soc_voltage).any():
        soc_est = 0.8 * soc_coulomb + 0.2 * soc_voltage
    elif np.isfinite(soc_coulomb).any():
        soc_est = soc_coulomb
    else:
        soc_est = soc_voltage
    soc_est = np.nan_to_num(soc_est, nan=50.0)

    power_w = voltage * current
    energy_wh = np.cumsum(power_w * dt / 3600.0)
    c_rate = current / nominal_capacity
    dv = np.gradient(voltage) if len(voltage) > 1 else np.zeros_like(voltage)
    di = np.gradient(current) if len(current) > 1 else np.zeros_like(current)
    dtemp = np.gradient(df["temperature_c"].to_numpy(dtype=float)) if len(df) > 1 else np.zeros(len(df))
    dcharge = np.gradient(charge) if len(charge) > 1 else np.zeros_like(charge)
    dv_dt = np.divide(dv, dt, out=np.zeros_like(dv, dtype=float), where=dt > 1e-9)
    di_dt = np.divide(di, dt, out=np.zeros_like(di, dtype=float), where=dt > 1e-9)
    dtemp_dt = np.divide(dtemp, dt, out=np.zeros_like(dtemp, dtype=float), where=dt > 1e-9)
    dq_dv = np.divide(dcharge, dv, out=np.zeros_like(dcharge, dtype=float), where=np.abs(dv) > 1e-6)
    dq_dv = np.clip(dq_dv, -500.0, 500.0)
    resistance = np.full(len(df), np.nan)
    valid = np.abs(di) > 1e-6
    resistance[valid] = np.clip(np.abs(dv[valid] / di[valid]) * 1000.0, 0, 500)

    df["dt_s"] = dt
    df["operation_mode_code"] = {"rest": 0, "charge": 1, "discharge": -1}.get(mode, 0)
    df["power_w"] = power_w
    df["abs_power_w"] = np.abs(power_w)
    df["energy_wh"] = energy_wh
    df["delta_charge_ah"] = current * dt / 3600.0
    df["coulomb_count_ah"] = current_integral_ah
    df["usable_capacity_ah"] = usable_capacity_ah
    df["nominal_capacity_ah"] = nominal_capacity
    df["c_rate"] = c_rate
    df["abs_current_a"] = np.abs(current)
    df["dv_dt_v_per_s"] = dv_dt
    df["di_dt_a_per_s"] = di_dt
    df["dt_dt_c_per_s"] = dtemp_dt
    df["dq_dv_ah_per_v"] = dq_dv
    df["soc_coulomb_pct"] = np.clip(soc_coulomb, 0, 100) if np.isfinite(soc_coulomb).any() else np.nan
    df["soc_voltage_pct"] = np.clip(soc_voltage, 0, 100) if np.isfinite(soc_voltage).any() else np.nan
    df["soc_estimated_pct"] = np.clip(soc_est, 0, 100)
    df["soh_estimated_pct"] = np.clip(usable_capacity_ah / nominal_capacity * 100.0, 0, 120) if usable_capacity_ah > 1e-9 else np.nan
    df["internal_resistance_est_mohm"] = pd.Series(resistance).interpolate(limit_direction="both").fillna(0).to_numpy()
    return df


def generate_reference_labels(
    data: pd.DataFrame,
    *,
    source_name: str,
    bol_capacity_ah: float,
    cycle_index: str = "",
    complete_reference_confirmed: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not complete_reference_confirmed:
        raise ValueError("请确认上传文件为一次完整参考充电或放电轨迹，才能生成正式标签。")
    if not np.isfinite(bol_capacity_ah) or bol_capacity_ah <= 0:
        raise ValueError("Q_BOL 必须为大于 0 的初始参考容量（Ah）。")
    if len(data) < 28:
        raise ValueError(f"{source_name} 数据点不足，至少需要 28 个连续采样点。")
    measured = add_physical_quantities(data, bol_capacity_ah)
    mode = infer_operation_mode(measured)
    if mode not in {"charge", "discharge"}:
        raise ValueError(f"{source_name} 无法识别为完整充电或放电轨迹。")

    q = measured["charge_ah"].to_numpy(dtype=float)
    q_progress = np.abs(q - q[0])
    q_capacity = float(np.nanmax(q_progress)) if len(q_progress) else 0.0
    dt = safe_dt_seconds(measured["time_s"].to_numpy(dtype=float))
    current = measured["current_a"].to_numpy(dtype=float)
    integrated_progress = np.cumsum(np.abs(current) * dt / 3600.0)
    integrated_progress -= integrated_progress[0] if len(integrated_progress) else 0.0
    integrated_capacity = float(np.nanmax(integrated_progress)) if len(integrated_progress) else 0.0

    if q_capacity >= bol_capacity_ah * 0.2:
        progress = q_progress
        cycle_capacity_ah = q_capacity
        capacity_basis = "recorded_charge_ah"
        soc_source = "recorded_capacity_track"
    else:
        progress = integrated_progress
        cycle_capacity_ah = integrated_capacity
        capacity_basis = "integrated_current_a"
        soc_source = "coulomb_integral_current_time"
    if cycle_capacity_ah <= 1e-9:
        raise ValueError(f"{source_name} 未检测到有效容量轨迹，无法生成标签。")
    coverage = cycle_capacity_ah / bol_capacity_ah
    if coverage < 0.5:
        raise ValueError(
            f"{source_name} 测得容量仅为 Q_BOL 的 {coverage * 100:.1f}%，不足以作为完整参考轨迹。"
        )
    if coverage > 1.2:
        raise ValueError(
            f"{source_name} 测得容量为 Q_BOL 的 {coverage * 100:.1f}%，请检查容量单位或 Q_BOL。"
        )

    progress_pct = np.clip(progress / cycle_capacity_ah * 100.0, 0, 100)
    soc = 100.0 - progress_pct if mode == "discharge" else progress_pct
    soh = float(np.clip(cycle_capacity_ah / bol_capacity_ah * 100.0, 0, 120))
    source_marker = f"{source_name} {' '.join(str(value) for value in data.get('source_dataset', []))}".lower()
    soh_basis = "second_life_start" if "second-life" in source_marker or "secondlife" in source_marker else "absolute_bol"
    labeled = measured.copy()
    labeled.insert(0, "cell_id", safe_filename(source_name))
    labeled.insert(1, "cycle_index", cycle_index.strip() or "reference_cycle")
    labeled.insert(2, "data_role", "validation")
    labeled["soc_raw_pct"] = soc
    labeled["soh_raw_pct"] = soh
    labeled["reference_capacity_ah"] = bol_capacity_ah
    labeled["measured_cycle_capacity_ah"] = cycle_capacity_ah
    labeled["label_method"] = "RPT_coulomb_count_with_Q_BOL"
    labeled["label_quality"] = "A_reference"
    labeled["label_grade"] = "A"
    labeled["soc_source"] = soc_source
    labeled["soh_source"] = "rpt_cycle_capacity_over_reference_capacity"
    labeled["soh_basis"] = soh_basis
    labeled["capacity_basis"] = capacity_basis
    labeled["operation_mode"] = mode
    audit = {
        "source": source_name,
        "rows": int(len(labeled)),
        "operation_mode": mode,
        "bol_capacity_ah": float(bol_capacity_ah),
        "measured_cycle_capacity_ah": cycle_capacity_ah,
        "soh_raw_pct": soh,
        "soc_start_pct": float(soc[0]),
        "soc_end_pct": float(soc[-1]),
        "coverage_pct": float(coverage * 100.0),
        "capacity_basis": capacity_basis,
        "soc_source": soc_source,
        "soh_source": "rpt_cycle_capacity_over_reference_capacity",
        "soh_basis": soh_basis,
        "label_method": "RPT_coulomb_count_with_Q_BOL",
        "label_quality": "A_reference",
        "label_grade": "A",
    }
    return labeled, audit


def export_reference_label_files(
    paths: list[str],
    bol_capacity_ah: float,
    *,
    cycle_index: str = "",
    complete_reference_confirmed: bool = False,
) -> dict[str, Any]:
    if not paths:
        raise ValueError("请上传至少一个完整参考充电或放电文件。")
    REFERENCE_LABEL_DIR.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().isoformat(timespec="seconds")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: list[dict[str, Any]] = []
    for path in paths:
        source_name = Path(path).name
        data = enrich_from_filename(read_table(path), source_name)
        labeled, audit = generate_reference_labels(
            data,
            source_name=source_name,
            bol_capacity_ah=bol_capacity_ah,
            cycle_index=cycle_index,
            complete_reference_confirmed=complete_reference_confirmed,
        )
        output_name = f"validation_{safe_filename(source_name)}_reference_labels_{timestamp}.csv"
        output = REFERENCE_LABEL_DIR / output_name
        labeled.to_csv(output, index=False, encoding="utf-8-sig")
        results.append(
            {
                **audit,
                "output_name": output_name,
                "output_path": str(output),
                "download_url": f"/downloads/reference-labels/{output_name}",
            }
        )
    manifest_path = REFERENCE_LABEL_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    event = {
        "generated_at": generated_at,
        "formal_use": "validation",
        "method": "RPT_coulomb_count_with_Q_BOL",
        "results": results,
    }
    manifest.append(event)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "generated_at": generated_at,
        "results": results,
        "manifest_path": str(manifest_path),
        "formal_ready": True,
        "note": "文件已生成 soc_raw_pct 与 soh_raw_pct，可作为独立验证集上传至模型评价模块。",
    }


def make_windows(records: list[BatteryRecord], window: int = 28, stride: int = 18) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs: list[np.ndarray] = []
    ys: list[list[float]] = []
    names: list[str] = []
    for record in records:
        if len(record.data) < window:
            continue
        values = record.data[FEATURES].to_numpy(dtype=float)
        soc_series = charge_based_soc_series(record.data)
        soh_series = record.data["soh_raw_pct"].to_numpy(dtype=float) if "soh_raw_pct" in record.data else None
        soh_label = record.soh if record.soh is not None else estimate_soh_from_charge(record.data, record.capacity_ah)
        if record.soc is None and soc_series is None:
            continue
        if soh_label is None:
            soh_label = 100.0
        if len(values) > 900:
            idx = np.linspace(0, len(values) - 1, 900).astype(int)
            values = values[idx]
            if soc_series is not None:
                soc_series = soc_series[idx]
            if soh_series is not None:
                soh_series = soh_series[idx]
        local_stride = max(stride, len(values) // 48)
        for start in range(0, max(1, len(values) - window), local_stride):
            segment = values[start : start + window]
            if len(segment) == window:
                target_idx = start + window - 1
                soc_label = (
                    float(soc_series[target_idx])
                    if record.soc_source == "row_label"
                    else record.soc if record.soc is not None else float(soc_series[target_idx])
                )
                window_soh_label = float(soh_series[target_idx]) if soh_series is not None else soh_label
                xs.append(segment)
                ys.append([soc_label / 100.0, window_soh_label / 100.0])
                names.append(record.name)
    if not xs:
        raise ValueError("没有足够的可预测序列；文件需要包含电压、电流/载荷、温度或容量 Q 等时序数据。")
    return np.stack(xs), np.asarray(ys, dtype=float), names


def make_feature_windows(records: list[BatteryRecord], window: int = 28, stride: int = 18) -> tuple[np.ndarray, list[str]]:
    xs: list[np.ndarray] = []
    names: list[str] = []
    for record in records:
        if len(record.data) < window:
            continue
        values = record.data[FEATURES].to_numpy(dtype=float)
        if len(values) > 900:
            idx = np.linspace(0, len(values) - 1, 900).astype(int)
            values = values[idx]
        local_stride = max(stride, len(values) // 48)
        for start in range(0, max(1, len(values) - window), local_stride):
            segment = values[start : start + window]
            if len(segment) == window:
                xs.append(segment)
                names.append(record.name)
    if not xs:
        raise ValueError("没有足够的序列窗口用于预测；请检查数据长度或必要特征。")
    return np.stack(xs), names


def standardize(train_x: np.ndarray, pred_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    mean = train_x.reshape(-1, train_x.shape[-1]).mean(axis=0)
    std = train_x.reshape(-1, train_x.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (pred_x - mean) / std, {"mean": mean.tolist(), "std": std.tolist()}


def series_for_chart(record: BatteryRecord, max_points: int = 220) -> dict[str, list[float]]:
    df = record.data
    idx = np.linspace(0, len(df) - 1, min(max_points, len(df))).astype(int)
    sampled = df.iloc[idx]
    result = {col: [float(v) for v in sampled[col].to_numpy()] for col in FEATURES}
    soc = charge_based_soc_series(df)
    if soc is not None:
        result["soc_curve"] = [float(v) for v in soc[idx]]
    return result


def safe_filename(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "battery_data"


def save_processed_records(records: list[BatteryRecord], role: str) -> list[dict[str, Any]]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for record in records:
        output = PROCESSED_DIR / f"{role}_{safe_filename(record.name)}_standardized.csv"
        df = record.data.copy()
        df.insert(0, "data_role", role)
        df.insert(0, "source_file", record.name)
        df["soc_label_pct"] = record.soc if record.soc is not None else np.nan
        df["soh_label_pct"] = record.soh if record.soh is not None else np.nan
        df.to_csv(output, index=False, encoding="utf-8-sig")
        manifest.append(
            {
                "role": role,
                "source": record.name,
                "soc_source": record.soc_source,
                "soh_source": record.soh_source,
                "path": str(output),
                "rows": int(len(df)),
                "columns": list(df.columns),
            }
        )
    return manifest


def write_processed_manifest(manifest: list[dict[str, Any]]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = PROCESSED_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def transform_with_scaler(x: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    mean = np.asarray(scaler["mean"], dtype=float)
    std = np.asarray(scaler["std"], dtype=float)
    return (x - mean) / std


def average_by_record(window_names: list[str], preds: np.ndarray) -> dict[str, np.ndarray]:
    by_file: dict[str, list[np.ndarray]] = {}
    for name, pred in zip(window_names, preds):
        by_file.setdefault(name, []).append(pred)
    return {name: np.mean(np.stack(items), axis=0) for name, items in by_file.items()}


def calibrated_windows(preds: np.ndarray, soc_cal: dict[str, float], soh_cal: dict[str, float]) -> np.ndarray:
    adjusted = preds.copy()
    adjusted[:, 0] = np.clip(
        [apply_linear_calibration(value * 100.0, soc_cal) / 100.0 for value in preds[:, 0]], 0, 1
    )
    adjusted[:, 1] = np.clip(
        [apply_linear_calibration(value * 100.0, soh_cal) / 100.0 for value in preds[:, 1]], 0, 1.2
    )
    return adjusted


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(actual) & np.isfinite(predicted)
    if not np.any(mask):
        return {"count": 0, "mae": None, "rmse": None, "r2": None, "max_abs_error": None}
    y = actual[mask]
    p = predicted[mask]
    residual = p - y
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = None if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot
    return {
        "count": int(len(y)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(r2) if r2 is not None else None,
        "max_abs_error": float(np.max(np.abs(residual))),
    }


def calculate_validation_metrics(
    records: list[BatteryRecord],
    window_names: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    include_proxy_soc: bool = False,
) -> dict[str, Any]:
    soc_sources = {"filename_label", "row_label"}
    if include_proxy_soc:
        soc_sources.add("physics_proxy")
    explicit_soc_names = {record.name for record in records if record.soc_source in soc_sources}
    soh_names = {record.name for record in records if record.soh_source in {"capacity_proxy", "row_label"}}
    formal_soc_names = {record.name for record in records if record.soc_source == "row_label"}
    formal_soh_names = {record.name for record in records if record.soh_source == "row_label"}
    soc_mask = np.asarray([name in explicit_soc_names for name in window_names], dtype=bool)
    soh_mask = np.asarray([name in soh_names for name in window_names], dtype=bool)
    formal_ready = bool(records) and all(
        record.soc_source == "row_label" and record.soh_source == "row_label" for record in records
    )
    return {
        "soc": regression_metrics(y_true[soc_mask, 0] * 100.0, y_pred[soc_mask, 0] * 100.0),
        "soh": regression_metrics(y_true[soh_mask, 1] * 100.0, y_pred[soh_mask, 1] * 100.0),
        "scope": {
            "validation_files": len(records),
            "soc_label_files": len(explicit_soc_names),
            "soh_label_files": len(soh_names),
            "soc_basis": (
                "逐点 SOC 真值列"
                if formal_soc_names
                else ("物理量推算 SOC 代理标签" if include_proxy_soc and explicit_soc_names else ("文件名中的实验 SOC 标签" if explicit_soc_names else "无独立 SOC 标签"))
            ),
            "soh_basis": "逐点 SOH 真值列" if formal_soh_names else ("可用容量/额定容量代理标签" if soh_names else "无独立 SOH 标签"),
            "formal_ready": formal_ready,
            "proxy_comparison": bool(include_proxy_soc and not formal_ready),
            "formal_requirement": "正式评价要求验证集内全部文件均提供独立测得的逐时刻 SOC 与循环容量衰减 SOH 真值标签",
        },
    }


def label_credibility(record: BatteryRecord, role: str) -> dict[str, Any]:
    soc_truth = record.soc_source == "row_label"
    soh_truth = record.soh_source == "row_label"
    if soc_truth and soh_truth:
        grade, score, title = "A", 100, "正式真值"
        note = "SOC 与 SOH 均来自逐点实测标签，可用于正式实验指标。"
    elif soc_truth or soh_truth:
        grade, score, title = "B", 80, "部分真值"
        note = "仅部分目标具有逐点真值，可正式评价对应目标。"
    elif record.soc_source == "filename_label" or record.soh_source == "capacity_proxy":
        grade, score, title = "C", 55, "实验代理"
        note = "标签由文件工况或容量关系获得，仅适合辅助检验与选优。"
    else:
        grade, score, title = "D", 30, "推算参考"
        note = "缺少可核验真值，只可用于预测展示或物理一致性检查。"
    return {
        "name": record.name,
        "role": role,
        "grade": grade,
        "score": score,
        "title": title,
        "soc_source": record.soc_source,
        "soh_source": record.soh_source,
        "formal_eligible": bool(soc_truth and soh_truth and role == "validation"),
        "note": note,
    }


def label_credibility_report(
    train_records: list[BatteryRecord],
    validation_records: list[BatteryRecord],
    prediction_records: list[BatteryRecord],
) -> dict[str, Any]:
    records = (
        [label_credibility(record, "train") for record in train_records]
        + [label_credibility(record, "validation") for record in validation_records]
        + [label_credibility(record, "prediction") for record in prediction_records]
    )
    validation = [item for item in records if item["role"] == "validation"]
    return {
        "records": records,
        "grade_counts": {grade: sum(item["grade"] == grade for item in records) for grade in ("A", "B", "C", "D")},
        "validation_average": float(np.mean([item["score"] for item in validation])) if validation else None,
        "formal_validation_files": sum(item["formal_eligible"] for item in validation),
        "legend": {
            "A": "SOC/SOH 逐点真值",
            "B": "单目标真值",
            "C": "文件工况或容量代理",
            "D": "物理推算或无标签",
        },
    }


def formal_evaluation_status(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if not metrics:
        return {
            "state": "waiting",
            "title": "等待独立验证集",
            "reportable": False,
            "message": "提供标注验证数据后，系统将判定指标能否进入正式实验报告。",
        }
    if metrics["scope"]["formal_ready"]:
        return {
            "state": "formal",
            "title": "正式实验评价已就绪",
            "reportable": True,
            "message": "SOC 与 SOH 均发现逐点真值，MAE、RMSE、R² 和最大绝对误差可用于报告。",
        }
    return {
        "state": "auxiliary",
        "title": "当前为辅助评价",
        "reportable": False,
        "message": "现有验证标签含代理量；结果可支持模型筛选，但不能表述为正式预测精度。",
    }


def calibration_reference(record: BatteryRecord, target: str) -> float | None:
    raw_col = f"{target}_raw_pct"
    if raw_col in record.data:
        return float(record.data[raw_col].mean())
    return getattr(record, target)


def fit_training_calibration(
    records: list[BatteryRecord],
    window_names: list[str],
    train_preds: np.ndarray,
) -> dict[str, dict[str, float]]:
    raw_by_name = average_by_record(window_names, train_preds)
    pairs: dict[str, list[tuple[float, float]]] = {"soc": [], "soh": []}
    for record in records:
        if record.name not in raw_by_name:
            continue
        for index, target in enumerate(("soc", "soh")):
            reference = calibration_reference(record, target)
            if reference is not None:
                pairs[target].append((raw_by_name[record.name][index] * 100.0, reference))
    return {
        "soc": fit_linear_calibration(pairs["soc"]),
        "soh": fit_linear_calibration(pairs["soh"]),
    }


def predictions_for_records(
    records: list[BatteryRecord],
    raw_by_name: dict[str, np.ndarray],
    soc_cal: dict[str, float],
    soh_cal: dict[str, float],
) -> list[dict[str, Any]]:
    predictions = []
    for record in records:
        avg = raw_by_name.get(record.name)
        if avg is not None:
            soc_pred = float(np.clip(apply_linear_calibration(avg[0] * 100.0, soc_cal), 0, 100))
            soh_pred = float(np.clip(apply_linear_calibration(avg[1] * 100.0, soh_cal), 0, 120))
            soc_curve = charge_based_soc_series(record.data)
            if record.soc is None and soc_curve is not None:
                soc_pred = float(np.clip(0.05 * soc_pred + 0.95 * float(soc_curve[-1]), 0, 100))
            charge_soh = estimate_soh_from_charge(record.data, record.capacity_ah)
            if record.soh is None and charge_soh is not None:
                soh_pred = float(np.clip(charge_soh, 0, 120))
        else:
            soc_pred = None
            soh_pred = None
        predictions.append(
            {
                **summarize_record(record),
                "soc_pred": soc_pred,
                "soh_pred": soh_pred,
                "series": series_for_chart(record),
            }
        )
    return predictions


def persist_champion_model(
    lstm_model: NumpyLSTMRegressor,
    transformer_model: NumpyTransformerRegressor,
    scaler: dict[str, list[float]],
    calibration: dict[str, dict[str, float]],
    train_records: list[BatteryRecord],
    validation_records: list[BatteryRecord],
    model_info: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_DIR / "champion_lstm_transformer.npz"
    np.savez_compressed(
        weights_path,
        lstm_W=lstm_model.W,
        lstm_b=lstm_model.b,
        lstm_Wy=lstm_model.Wy,
        lstm_by=lstm_model.by,
        transformer_W_in=transformer_model.W_in,
        transformer_b_in=transformer_model.b_in,
        transformer_Wq=transformer_model.Wq,
        transformer_Wk=transformer_model.Wk,
        transformer_Wv=transformer_model.Wv,
        transformer_Wo=transformer_model.Wo,
        transformer_Wff1=transformer_model.Wff1,
        transformer_bff1=transformer_model.bff1,
        transformer_Wff2=transformer_model.Wff2,
        transformer_bff2=transformer_model.bff2,
        transformer_head_coef=transformer_model.head_coef,
        scaler_mean=np.asarray(scaler["mean"], dtype=float),
        scaler_std=np.asarray(scaler["std"], dtype=float),
        soc_cal=np.asarray([calibration["soc"]["a"], calibration["soc"]["b"]], dtype=float),
        soh_cal=np.asarray([calibration["soh"]["a"], calibration["soh"]["b"]], dtype=float),
    )
    training_files: list[str] = []
    for record in train_records:
        output = MODEL_DIR / f"champion_training_{safe_filename(record.name)}.csv"
        exported = record.data.copy()
        exported.insert(0, "source_file", record.name)
        exported.insert(1, "data_role", "champion_train")
        exported.to_csv(output, index=False, encoding="utf-8-sig")
        training_files.append(str(output))
    metadata = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": "LSTM + Transformer Encoder ensemble",
        "selection": selection,
        "features": FEATURES,
        "training_sources": [record.name for record in train_records],
        "validation_sources": [record.name for record in validation_records],
        "model_info": model_info,
        "weights_path": str(weights_path),
        "training_files": training_files,
        "label_warning": "本次 finaldata 数据不含独立 SOC/SOH 真值，冠军选择依据物理代理一致性分数，不属于正式精度结论。",
    }
    metadata_path = MODEL_DIR / "champion_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "weights_path": str(weights_path),
        "metadata_path": str(metadata_path),
        "training_files": training_files,
        "saved_at": metadata["saved_at"],
    }


def run_champion_prediction(prediction_paths: list[str]) -> dict[str, Any]:
    weights_path = MODEL_DIR / "champion_lstm_transformer.npz"
    metadata_path = MODEL_DIR / "champion_metadata.json"
    if not weights_path.exists() or not metadata_path.exists():
        raise ValueError("尚未生成冠军模型；请先运行双向交叉检验。")
    if not prediction_paths:
        raise ValueError("请上传需要由冠军模型预测的数据文件。")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(weights_path) as bundle:
        lstm_model = NumpyLSTMRegressor(
            input_dim=len(FEATURES),
            hidden_dim=int(bundle["lstm_Wy"].shape[0]),
            output_dim=int(bundle["lstm_Wy"].shape[1]),
        )
        lstm_model.W = bundle["lstm_W"]
        lstm_model.b = bundle["lstm_b"]
        lstm_model.Wy = bundle["lstm_Wy"]
        lstm_model.by = bundle["lstm_by"]
        transformer_model = NumpyTransformerRegressor(
            input_dim=len(FEATURES),
            model_dim=int(bundle["transformer_W_in"].shape[1]),
            heads=int(bundle["transformer_Wq"].shape[0]),
            output_dim=int(bundle["transformer_head_coef"].shape[1]),
        )
        transformer_model.W_in = bundle["transformer_W_in"]
        transformer_model.b_in = bundle["transformer_b_in"]
        transformer_model.Wq = bundle["transformer_Wq"]
        transformer_model.Wk = bundle["transformer_Wk"]
        transformer_model.Wv = bundle["transformer_Wv"]
        transformer_model.Wo = bundle["transformer_Wo"]
        transformer_model.Wff1 = bundle["transformer_Wff1"]
        transformer_model.bff1 = bundle["transformer_bff1"]
        transformer_model.Wff2 = bundle["transformer_Wff2"]
        transformer_model.bff2 = bundle["transformer_bff2"]
        transformer_model.head_coef = bundle["transformer_head_coef"]
        scaler = {"mean": bundle["scaler_mean"].tolist(), "std": bundle["scaler_std"].tolist()}
        calibration = {
            "soc": {"a": float(bundle["soc_cal"][0]), "b": float(bundle["soc_cal"][1])},
            "soh": {"a": float(bundle["soh_cal"][0]), "b": float(bundle["soh_cal"][1])},
        }
    records = load_records(prediction_paths)
    prediction_x, prediction_names = make_feature_windows(records)
    x_std = transform_with_scaler(prediction_x, scaler)
    model_info = metadata["model_info"]
    lstm_weight = float(model_info["lstm_weight"])
    transformer_weight = float(model_info["transformer_weight"])
    raw = lstm_model.predict(x_std) * lstm_weight + transformer_model.predict(x_std) * transformer_weight
    predictions = predictions_for_records(
        records, average_by_record(prediction_names, raw), calibration["soc"], calibration["soh"]
    )
    return {
        "features": FEATURES,
        "window": int(prediction_x.shape[1]),
        "samples": int(prediction_x.shape[0]),
        "training_samples": None,
        "validation_samples": None,
        "prediction_samples": int(prediction_x.shape[0]),
        "loss": [],
        "model_info": model_info,
        "calibration": calibration,
        "split_info": {"train_files": 0, "validation_files": 0, "prediction_files": len(prediction_paths)},
        "validation_metrics": None,
        "formal_evaluation": formal_evaluation_status(None),
        "label_credibility": label_credibility_report([], [], records),
        "baseline_comparison": [],
        "predictions": predictions,
        "metric_note": "当前结果使用已保存的冠军模型直接推理，不重新训练。",
        "soh_note": "当前预测使用双向代理选优后的冠军模型；未含独立 SOH 真值的数据仍应视为容量健康指数预测。",
        "champion_active": True,
        "model_artifact": {
            "weights_path": str(weights_path),
            "metadata_path": str(metadata_path),
            "training_files": metadata.get("training_files", []),
            "saved_at": metadata.get("saved_at"),
        },
    }


def run_partitioned_pipeline(
    train_paths: list[str],
    validation_paths: list[str],
    prediction_paths: list[str],
    *,
    include_proxy_soc: bool = False,
    save_processed: bool = True,
    champion_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not train_paths:
        raise ValueError("训练集不能为空；请先提供用于拟合模型的数据文件。")
    train_records = load_records(train_paths)
    validation_records = load_records(validation_paths) if validation_paths else []
    prediction_records = load_records(prediction_paths) if prediction_paths else []
    processed_manifest = []
    if save_processed:
        processed_manifest = (
            save_processed_records(train_records, "train")
            + save_processed_records(validation_records, "validation")
            + save_processed_records(prediction_records, "prediction")
        )
        write_processed_manifest(processed_manifest)
    train_x, train_y, train_window_names = make_windows(train_records)
    train_x_std, _, scaler = standardize(train_x, train_x)
    lstm_model = NumpyLSTMRegressor(input_dim=len(FEATURES), hidden_dim=14, output_dim=2)
    losses = lstm_model.fit(train_x_std, train_y, epochs=80, lr=0.012, batch_size=24)
    lstm_train_preds = lstm_model.predict(train_x_std)
    transformer_model = NumpyTransformerRegressor(input_dim=len(FEATURES), model_dim=24, heads=3, output_dim=2)
    transformer_loss = transformer_model.fit(train_x_std, train_y, ridge=0.08)
    transformer_train_preds = transformer_model.predict(train_x_std)
    lstm_loss = float(np.mean((lstm_train_preds - train_y) ** 2))
    transformer_train_loss = float(np.mean((transformer_train_preds - train_y) ** 2))
    lstm_weight = 1.0 / ((lstm_loss + 1e-6) ** 2)
    transformer_weight = 1.0 / ((transformer_train_loss + 1e-6) ** 2)
    def predict(x_std: np.ndarray) -> np.ndarray:
        return (
            lstm_model.predict(x_std) * lstm_weight + transformer_model.predict(x_std) * transformer_weight
        ) / (lstm_weight + transformer_weight)

    train_preds = predict(train_x_std)
    ensemble_loss = float(np.mean((train_preds - train_y) ** 2))
    calibrations = {
        "LSTM": fit_training_calibration(train_records, train_window_names, lstm_train_preds),
        "Transformer": fit_training_calibration(train_records, train_window_names, transformer_train_preds),
        "LSTM + Transformer": fit_training_calibration(train_records, train_window_names, train_preds),
    }
    soc_cal = calibrations["LSTM + Transformer"]["soc"]
    soh_cal = calibrations["LSTM + Transformer"]["soh"]
    validation_metrics = None
    validation_predictions: list[dict[str, Any]] = []
    baseline_comparison: list[dict[str, Any]] = []
    validation_samples = 0
    if validation_records:
        validation_x, validation_y, validation_names = make_windows(validation_records)
        validation_x_std = transform_with_scaler(validation_x, scaler)
        validation_raw = predict(validation_x_std)
        validation_adjusted = calibrated_windows(validation_raw, soc_cal, soh_cal)
        validation_metrics = calculate_validation_metrics(
            validation_records, validation_names, validation_y, validation_adjusted, include_proxy_soc
        )
        baseline_raw = {
            "LSTM": lstm_model.predict(validation_x_std),
            "Transformer": transformer_model.predict(validation_x_std),
            "LSTM + Transformer": validation_raw,
        }
        for model_name, raw_values in baseline_raw.items():
            model_cal = calibrations[model_name]
            metrics = calculate_validation_metrics(
                validation_records,
                validation_names,
                validation_y,
                calibrated_windows(raw_values, model_cal["soc"], model_cal["soh"]),
                include_proxy_soc,
            )
            baseline_comparison.append(
                {
                    "model": model_name,
                    "metrics": metrics,
                    "score": comparison_score(metrics),
                    "calibration_basis": "仅由训练集拟合",
                }
            )
        finite_scores = [item["score"] for item in baseline_comparison if math.isfinite(item["score"])]
        best_score = min(finite_scores) if finite_scores else None
        for item in baseline_comparison:
            item["best"] = best_score is not None and abs(item["score"] - best_score) < 1e-12
        validation_predictions = predictions_for_records(
            validation_records, average_by_record(validation_names, validation_raw), soc_cal, soh_cal
        )
        validation_samples = int(validation_x.shape[0])

    prediction_samples = 0
    if prediction_records:
        prediction_x, prediction_names = make_feature_windows(prediction_records)
        prediction_raw = predict(transform_with_scaler(prediction_x, scaler))
        predictions = predictions_for_records(
            prediction_records, average_by_record(prediction_names, prediction_raw), soc_cal, soh_cal
        )
        prediction_samples = int(prediction_x.shape[0])
    else:
        predictions = validation_predictions
        prediction_samples = validation_samples
    model_info = {
        "name": "LSTM + Transformer Encoder ensemble",
        "lstm_loss": lstm_loss,
        "transformer_loss": transformer_loss,
        "transformer_train_loss": transformer_train_loss,
        "ensemble_loss": ensemble_loss,
        "lstm_weight": float(lstm_weight / (lstm_weight + transformer_weight)),
        "transformer_weight": float(transformer_weight / (lstm_weight + transformer_weight)),
    }
    model_artifact = None
    if champion_selection is not None:
        model_artifact = persist_champion_model(
            lstm_model,
            transformer_model,
            scaler,
            {"soc": soc_cal, "soh": soh_cal},
            train_records,
            validation_records,
            model_info,
            champion_selection,
        )
    return {
        "features": FEATURES,
        "window": int(train_x.shape[1]),
        "samples": prediction_samples,
        "training_samples": int(train_x.shape[0]),
        "validation_samples": validation_samples,
        "prediction_samples": prediction_samples,
        "loss": [float(v) for v in losses],
        "model_info": model_info,
        "scaler": scaler,
        "calibration": {"soc": soc_cal, "soh": soh_cal},
        "processed_files": processed_manifest,
        "split_info": {
            "train_files": len(train_paths),
            "validation_files": len(validation_paths),
            "prediction_files": len(prediction_paths),
            "train_records": len(train_records),
            "validation_records": len(validation_records),
            "prediction_records": len(prediction_records),
        },
        "validation_metrics": validation_metrics,
        "formal_evaluation": formal_evaluation_status(validation_metrics),
        "label_credibility": label_credibility_report(train_records, validation_records, prediction_records),
        "baseline_comparison": baseline_comparison,
        "validation_predictions": validation_predictions,
        "predictions": predictions,
        "model_artifact": model_artifact,
        "metric_note": (
            "验证集已检测到逐点 SOC/SOH 真值列，本次 MAE、RMSE、R² 与最大绝对误差可作为独立正式指标。"
            if validation_metrics and validation_metrics["scope"]["formal_ready"]
            else (
                "本次双向比较使用物理量推算 SOC 与容量代理 SOH 作为一致性指标，仅用于两组数据选优；接入逐点真值后才能作为正式精度。"
                if include_proxy_soc
                else "SOC 指标仅统计验证集中含标签的窗口；当前 SOH 若来自容量代理仅用于流程检验，接入逐点 SOC/SOH 真值后才能作为完整正式指标。"
            )
        ),
        "soh_note": "SOH 优先使用文件名容量或容量 Q 的可用容量估计；若文件缺少额定容量和循环老化标签，则显示为容量健康指数基线，后续可接入真实 SOH 标签替换。",
    }


def run_pipeline(paths: list[str]) -> dict[str, Any]:
    """Compatibility path for earlier single-file uploads; results are demo predictions only."""
    return run_partitioned_pipeline(paths, [], paths)


def default_partition() -> tuple[list[str], list[str], list[str]]:
    existing = default_test_files()
    if len(existing) < 3:
        return existing, [], existing
    labelled = [path for path in existing if infer_soc(Path(path).name) is not None]
    validation = labelled[-2:-1] if len(labelled) >= 2 else [existing[-2]]
    prediction = labelled[-1:] if labelled else [existing[-1]]
    withheld = set(validation + prediction)
    train = [path for path in existing if path not in withheld]
    return train, validation, prediction


def comparison_score(metrics: dict[str, Any] | None) -> float:
    if not metrics:
        return float("inf")
    rmse_values = [
        metrics[target]["rmse"]
        for target in ("soc", "soh")
        if metrics[target]["rmse"] is not None
    ]
    return float(np.mean(rmse_values)) if rmse_values else float("inf")


def run_bidirectional_comparison(group_a: list[str], group_b: list[str]) -> dict[str, Any]:
    if not group_a or not group_b:
        raise ValueError("双向检验需要同时提供 A 组与 B 组数据。")
    directions = [
        ("A 组训练 / B 组检验", group_a, group_b),
        ("B 组训练 / A 组检验", group_b, group_a),
    ]
    experiments = []
    for label, train_paths, validation_paths in directions:
        result = run_partitioned_pipeline(
            train_paths,
            validation_paths,
            [],
            include_proxy_soc=True,
            save_processed=False,
        )
        experiments.append(
            {
                "label": label,
                "train_sources": [Path(path).name for path in train_paths],
                "validation_sources": [Path(path).name for path in validation_paths],
                "score": comparison_score(result["validation_metrics"]),
                "result": result,
            }
        )
    winner_index = int(np.argmin([experiment["score"] for experiment in experiments]))
    winner = experiments[winner_index]
    _, winner_train, winner_validation = directions[winner_index]
    selection = {
        "comparison_type": "bidirectional_proxy_consistency",
        "winner": winner["label"],
        "winner_score": winner["score"],
        "candidate_scores": {experiment["label"]: experiment["score"] for experiment in experiments},
    }
    champion_result = run_partitioned_pipeline(
        winner_train,
        winner_validation,
        [],
        include_proxy_soc=True,
        save_processed=False,
        champion_selection=selection,
    )
    return {
        "comparison_type": "bidirectional_proxy_consistency",
        "experiments": experiments,
        "champion": {
            "index": winner_index,
            "label": winner["label"],
            "score": winner["score"],
            "train_sources": winner["train_sources"],
            "validation_sources": winner["validation_sources"],
            "artifact": champion_result["model_artifact"],
            "result": champion_result,
        },
        "note": "两份 MAT 数据均未检测到独立 SOC/SOH 真值；选择依据物理代理一致性 RMSE 综合分，分数越低越适合作为当前模型训练基线。",
    }


def publish_training_event(event: dict[str, Any]) -> dict[str, Any]:
    try:
        from tools.training_reporting import publish_training_event as publish

        return publish(ROOT_DIR, event)
    except Exception as exc:
        return {"error": f"训练已完成，但日志生成失败：{exc}"}


def record_comparison_training(result: dict[str, Any], title: str) -> dict[str, Any]:
    champion = result["champion"]
    experiments = []
    for item in result["experiments"]:
        metrics = item["result"]["validation_metrics"]
        experiments.append(
            {
                "label": item["label"],
                "train_sources": item["train_sources"],
                "validation_sources": item["validation_sources"],
                "score": item["score"],
                "soc_rmse": metrics["soc"]["rmse"],
                "soh_rmse": metrics["soh"]["rmse"],
                "soc_mae": metrics["soc"]["mae"],
                "soh_mae": metrics["soh"]["mae"],
                "validation_samples": item["result"]["validation_samples"],
            }
        )
    validation_series = {}
    validation_predictions = champion["result"].get("validation_predictions") or []
    if validation_predictions:
        validation_series = validation_predictions[0].get("series", {})
    return publish_training_event(
        {
            "type": "bidirectional_comparison",
            "title": title,
            "experiments": experiments,
            "champion": {
                "label": champion["label"],
                "score": champion["score"],
                "train_sources": champion["train_sources"],
                "validation_sources": champion["validation_sources"],
                "artifact": champion["artifact"],
                "validation_series": validation_series,
            },
        }
    )


def record_partitioned_training(
    result: dict[str, Any],
    title: str,
    train_paths: list[str],
    validation_paths: list[str],
    prediction_paths: list[str],
) -> dict[str, Any]:
    return publish_training_event(
        {
            "type": "partitioned_training",
            "title": title,
            "train_sources": [Path(path).name for path in train_paths],
            "validation_sources": [Path(path).name for path in validation_paths],
            "prediction_sources": [Path(path).name for path in prediction_paths],
            "metrics": result.get("validation_metrics"),
            "model_info": result.get("model_info"),
            "metric_note": result.get("metric_note"),
            "formal_evaluation": result.get("formal_evaluation"),
            "label_credibility": result.get("label_credibility"),
            "baseline_comparison": result.get("baseline_comparison"),
        }
    )


def fit_linear_calibration(pairs: list[tuple[float, float | None]]) -> dict[str, float]:
    clean = [(float(x), float(y)) for x, y in pairs if y is not None and np.isfinite(x) and np.isfinite(y)]
    if len(clean) < 2 or len({round(y, 6) for _, y in clean}) < 2:
        return {"a": 1.0, "b": 0.0}
    x = np.asarray([p[0] for p in clean])
    y = np.asarray([p[1] for p in clean])
    if float(np.std(x)) < 1e-6:
        return {"a": 1.0, "b": float(np.mean(y - x))}
    a, b = np.polyfit(x, y, deg=1)
    return {"a": float(a), "b": float(b)}


def apply_linear_calibration(value: float, cal: dict[str, float]) -> float:
    return float(cal.get("a", 1.0) * value + cal.get("b", 0.0))


def get_development_log() -> dict[str, Any]:
    from tools.development_log import development_log_payload

    return development_log_payload(ROOT_DIR)


def save_development_suggestion(payload: dict[str, Any]) -> dict[str, Any]:
    from tools.development_log import append_suggestion

    return append_suggestion(ROOT_DIR, payload)


def champion_summary_payload() -> dict[str, Any]:
    metadata_path = MODEL_DIR / "champion_metadata.json"
    weights_path = MODEL_DIR / "champion_lstm_transformer.npz"
    if not metadata_path.exists() or not weights_path.exists():
        return {
            "ready": False,
            "title": "尚未生成冠军模型",
            "message": "完成一次正式训练或冠军晋级后，这里会展示模型摘要、A 级验证指标和分段审核结果。",
        }
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    evidence = metadata.get("validation_evidence") or {}
    overall = evidence.get("overall") or {}
    criteria = evidence.get("criteria") or {}
    promotion_record_text = metadata.get("promotion_record") or ""
    promotion_record = Path(promotion_record_text) if promotion_record_text else None
    segment_record: dict[str, Any] = {}
    if promotion_record and promotion_record.exists():
        segment_record = json.loads(promotion_record.read_text(encoding="utf-8"))
    else:
        record_dir = ROOT_DIR / "transfer_calibration" / "segmented_analysis" / "records"
        records = sorted(record_dir.glob("SEG-*.json")) if record_dir.exists() else []
        if records:
            segment_record = json.loads(records[-1].read_text(encoding="utf-8"))
    if not overall:
        overall = segment_record.get("overall") or {}
    if not criteria:
        criteria = segment_record.get("criteria") or {}
    old_metrics = overall.get("old") or {}
    candidate_metrics = overall.get("candidate") or {}
    return {
        "ready": True,
        "model_name": metadata.get("model_name") or metadata.get("model_info", {}).get("name") or "冠军模型",
        "saved_at": metadata.get("saved_at"),
        "weights_path": str(weights_path),
        "metadata_path": str(metadata_path),
        "strategy": metadata.get("model_info", {}).get("transfer_strategy") or "LSTM + Transformer ensemble",
        "promotion_status": metadata.get("promotion_status") or "active",
        "transfer_layer": metadata.get("transfer_layer") or {},
        "previous_backup": metadata.get("previous_champion_backup") or {},
        "promotion_record": str(promotion_record) if promotion_record else "",
        "overall": {
            "old_score": old_metrics.get("score"),
            "candidate_score": candidate_metrics.get("score"),
            "improvement_pct": overall.get("score_improvement_pct"),
            "old_soc_rmse": (old_metrics.get("soc") or {}).get("rmse"),
            "candidate_soc_rmse": (candidate_metrics.get("soc") or {}).get("rmse"),
            "old_soh_rmse": (old_metrics.get("soh") or {}).get("rmse"),
            "candidate_soh_rmse": (candidate_metrics.get("soh") or {}).get("rmse"),
            "old_soc_mae": (old_metrics.get("soc") or {}).get("mae"),
            "candidate_soc_mae": (candidate_metrics.get("soc") or {}).get("mae"),
            "old_soh_mae": (old_metrics.get("soh") or {}).get("mae"),
            "candidate_soh_mae": (candidate_metrics.get("soh") or {}).get("mae"),
        },
        "criteria": criteria,
        "window_count": segment_record.get("window_count"),
        "validation_files": segment_record.get("validation_files") or [],
        "soc_segments": segment_record.get("soc_segments") or [],
        "soh_segments": segment_record.get("soh_segments") or [],
        "figures": segment_record.get("figures") or evidence.get("figures") or [],
        "report_path": segment_record.get("report_path") or promotion_record_text,
    }


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>磷酸铁锂 SOC / SOH 预测 MVP</title>
  <style>
    :root {
      --ink: #13211c;
      --muted: #5f6f69;
      --jade: #1f8a70;
      --ginkgo: #e7b84f;
      --rose: #ff7aa8;
      --sky: #6cc6ff;
      --violet: #8c7bff;
      --paper: rgba(255, 255, 255, .82);
      --line: rgba(19, 33, 28, .2);
      --tech-font: "Bahnschrift", "Rajdhani", "Agency FB", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
      --display-font: "YouYuan", "Microsoft YaHei UI", "PingFang SC", sans-serif;
      --mono-font: "Cascadia Mono", "Consolas", "Lucida Console", monospace;
      font-family: var(--tech-font);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: var(--tech-font);
      background:
        radial-gradient(circle at 12% 18%, rgba(255,122,168,.28), transparent 22%),
        radial-gradient(circle at 82% 10%, rgba(108,198,255,.34), transparent 25%),
        radial-gradient(circle at 72% 72%, rgba(231,184,79,.32), transparent 28%),
        linear-gradient(135deg, #fef7fb 0%, #e7f8ff 36%, #fff8dc 68%, #e5f8ed 100%);
      overflow-x: hidden;
    }
    body:before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: -3;
      background-image:
        linear-gradient(rgba(31,138,112,.055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(31,138,112,.055) 1px, transparent 1px);
      background-size: 34px 34px;
      mask-image: linear-gradient(180deg, rgba(0,0,0,.72), rgba(0,0,0,.12));
    }
    body:after {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: -2;
      opacity: .72;
      background:
        linear-gradient(90deg, transparent 0 7%, rgba(32, 236, 196, .2) 7% 7.18%, transparent 7.18% 17%, rgba(108,198,255,.18) 17% 17.16%, transparent 17.16% 100%),
        linear-gradient(0deg, transparent 0 12%, rgba(32, 236, 196, .14) 12% 12.2%, transparent 12.2% 34%, rgba(231,184,79,.16) 34% 34.2%, transparent 34.2% 100%),
        radial-gradient(circle at 7% 22%, rgba(32,236,196,.42) 0 3px, transparent 4px),
        radial-gradient(circle at 28% 76%, rgba(108,198,255,.36) 0 3px, transparent 4px),
        radial-gradient(circle at 86% 18%, rgba(231,184,79,.42) 0 4px, transparent 5px),
        radial-gradient(circle at 93% 68%, rgba(255,122,168,.36) 0 3px, transparent 4px);
      background-size: 220px 150px, 240px 180px, 260px 220px, 320px 220px, 300px 260px, 260px 240px;
      filter: blur(.25px);
      mask-image: linear-gradient(180deg, rgba(0,0,0,.46), rgba(0,0,0,.72) 42%, rgba(0,0,0,.22));
    }
    .techOverlay {
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: -1;
      opacity: .78;
    }
    #leavesLayer {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      pointer-events: none;
      z-index: 2;
    }
    .landscape {
      position: fixed;
      inset: auto 0 0 0;
      height: 38vh;
      pointer-events: none;
      opacity: .9;
      z-index: -2;
      filter: drop-shadow(0 -12px 22px rgba(69,105,98,.12));
    }
    .wrap { width: min(1180px, calc(100% - 32px)); margin: 0 auto; padding: 24px 0 32px; position: relative; z-index: 3; }
    header {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 18px;
      align-items: end;
      padding: 24px 18px 20px;
      border-bottom: 3px solid rgba(19,33,28,.22);
      position: relative;
      min-height: 128px;
      border-radius: 8px;
      overflow: hidden;
      background:
        linear-gradient(90deg, rgba(255,255,255,.92), rgba(255,255,255,.72) 52%, rgba(232,248,255,.48)),
        radial-gradient(circle at 18% 22%, rgba(231,184,79,.34), transparent 22%),
        radial-gradient(circle at 76% 28%, rgba(108,198,255,.24), transparent 28%);
      box-shadow: inset 0 0 0 1px rgba(255,255,255,.62), 0 14px 34px rgba(47,74,66,.08);
    }
    header:after {
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      bottom: -7px;
      height: 4px;
      background: repeating-linear-gradient(90deg, var(--rose), var(--rose) 24px, var(--ginkgo) 24px, var(--ginkgo) 48px, var(--sky) 48px, var(--sky) 72px);
      border-radius: 999px;
    }
    header:before {
      content: "";
      position: absolute;
      inset: 0;
      z-index: 0;
      pointer-events: none;
      opacity: .82;
      filter: blur(1.2px);
      background:
        linear-gradient(90deg, transparent 0 9%, rgba(31,138,112,.16) 9% 9.35%, transparent 9.35% 14%, rgba(31,138,112,.16) 14% 14.35%, transparent 14.35% 100%),
        linear-gradient(0deg, rgba(19,33,28,.16) 0 3px, transparent 3px 100%),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 180'%3E%3Cpath d='M0 142 C180 104 268 128 382 88 C500 46 646 86 760 54 C918 10 1038 62 1200 24 L1200 180 L0 180 Z' fill='%2399cbbb' fill-opacity='.46'/%3E%3Cpath d='M74 138 L74 92 L92 92 L92 138 M118 138 L118 80 L138 80 L138 138 M164 138 L164 88 L184 88 L184 138' stroke='%232f6459' stroke-width='8' stroke-linecap='round' fill='none' opacity='.42'/%3E%3Cpath d='M228 138 L228 78 L342 78 L342 138 M244 78 L285 43 L326 78 M260 138 L260 103 M286 138 L286 99 M312 138 L312 103' stroke='%232f6459' stroke-width='8' stroke-linecap='round' stroke-linejoin='round' fill='none' opacity='.42'/%3E%3Cpath d='M760 140 L760 70 L930 70 L930 140 M784 70 L845 28 L906 70 M798 140 L798 98 M842 140 L842 90 M886 140 L886 98' stroke='%232f6459' stroke-width='9' stroke-linecap='round' stroke-linejoin='round' fill='none' opacity='.38'/%3E%3Cpath d='M430 145 C462 104 510 104 542 145 M558 145 C590 102 642 102 674 145' stroke='%23d8a930' stroke-width='11' stroke-linecap='round' fill='none' opacity='.46'/%3E%3Cpath d='M1030 136 c30-34 66-34 96 0' stroke='%23d8a930' stroke-width='10' stroke-linecap='round' fill='none' opacity='.42'/%3E%3Ccircle cx='498' cy='86' r='10' fill='%23e7b84f' opacity='.42'/%3E%3Ccircle cx='620' cy='80' r='8' fill='%23e7b84f' opacity='.38'/%3E%3Cpath d='M20 154 H1180' stroke='%232f6459' stroke-width='6' stroke-linecap='round' opacity='.34'/%3E%3C/svg%3E");
      background-repeat: repeat, repeat, no-repeat;
      background-size: 120px 44px, 100% 100%, cover;
      background-position: right 18px top 18px, left bottom, center bottom;
      mask-image: linear-gradient(90deg, rgba(0,0,0,.2), rgba(0,0,0,.68) 28%, rgba(0,0,0,.75));
    }
    header > * { position: relative; z-index: 1; }
    h1 {
      margin: 0;
      font-size: clamp(28px, 4vw, 48px);
      letter-spacing: 0;
      line-height: 1.12;
      color: #14211d;
      text-shadow: 3px 3px 0 rgba(255,255,255,.92), 6px 6px 0 rgba(231,184,79,.35);
      font-family: var(--display-font);
      font-weight: 900;
    }
    .tagline { margin: 10px 0 0; color: var(--muted); max-width: 760px; line-height: 1.7; font-family: var(--tech-font); font-weight: 650; }
    .devLogLink {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-top: 12px;
      padding: 8px 12px;
      border: 1px solid rgba(31,138,112,.38);
      border-radius: 6px;
      color: #146855;
      background: rgba(255,255,255,.64);
      text-decoration: none;
      font: 700 13px var(--tech-font);
    }
    .devLogLink:hover { border-color: var(--ginkgo); background: #fff; }
    .championOverview {
      margin-top: 16px;
      padding: 16px;
      border: 3px solid rgba(19,33,28,.78);
      border-radius: 8px;
      position: relative;
      overflow: hidden;
      background:
        linear-gradient(112deg, rgba(7,28,34,.94), rgba(12,78,72,.9) 48%, rgba(24,43,72,.88)),
        repeating-linear-gradient(90deg, rgba(32,236,196,.08) 0 1px, transparent 1px 30px);
      color: #ebfffb;
      box-shadow: 8px 8px 0 rgba(31,138,112,.24), 0 18px 54px rgba(19,33,28,.14);
    }
    .championOverview:before {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      opacity: .72;
      background:
        radial-gradient(circle at 92% 12%, rgba(108,198,255,.24), transparent 18%),
        linear-gradient(90deg, transparent 0 16%, rgba(32,236,196,.16) 16% 16.2%, transparent 16.2% 56%, rgba(231,184,79,.14) 56% 56.2%, transparent 56.2%),
        linear-gradient(0deg, transparent 0 28%, rgba(32,236,196,.11) 28% 28.25%, transparent 28.25%);
    }
    .championOverview > * { position: relative; z-index: 1; }
    .championTop {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 12px;
      align-items: start;
      margin-bottom: 12px;
    }
    .championKicker {
      color: #9ffbe9;
      font: 800 12px var(--mono-font);
      letter-spacing: .08em;
      text-transform: uppercase;
    }
    .championTitle {
      margin: 5px 0 6px;
      color: #fff;
      font: 900 22px var(--display-font);
      line-height: 1.25;
      text-shadow: 0 0 18px rgba(32,236,196,.28);
    }
    .championDesc { margin: 0; color: #cbe9e4; line-height: 1.55; font-size: 13px; }
    .championState {
      justify-self: end;
      padding: 8px 11px;
      border-radius: 6px;
      border: 1px solid rgba(231,184,79,.72);
      color: #ffe49c;
      background: rgba(231,184,79,.12);
      font: 800 12px var(--mono-font);
      white-space: nowrap;
    }
    .championSummaryGrid {
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 10px;
      margin: 12px 0;
    }
    .championMetric {
      min-height: 94px;
      padding: 12px;
      border: 1px solid rgba(32,236,196,.28);
      border-radius: 8px;
      background: rgba(255,255,255,.08);
      box-shadow: inset 0 0 22px rgba(32,236,196,.08);
    }
    .championMetric span { display: block; color: #b8d8d2; font-size: 12px; }
    .championMetric strong { display: block; margin-top: 7px; color: #fff; font: 900 23px var(--mono-font); }
    .championMetric small { display: block; margin-top: 6px; color: #93f1df; font-size: 12px; line-height: 1.35; }
    .championAudit {
      display: grid;
      grid-template-columns: minmax(260px, .9fr) 1fr;
      gap: 10px;
      align-items: stretch;
    }
    .auditCard {
      padding: 12px;
      border: 1px solid rgba(108,198,255,.28);
      border-radius: 8px;
      background: rgba(255,255,255,.07);
    }
    .auditCard h3 { margin: 0 0 9px; color: #fff; font: 800 15px var(--display-font); }
    .auditList { display: grid; gap: 7px; }
    .auditRow {
      display: grid;
      grid-template-columns: minmax(76px, .9fr) minmax(96px, 1fr) auto;
      gap: 8px;
      align-items: center;
      color: #d9fcf5;
      font-size: 12px;
    }
    .auditRow b { color: #fff; font-family: var(--mono-font); }
    .auditRow em { color: #9ffbe9; font-style: normal; font-family: var(--mono-font); }
    .auditDecision {
      margin-top: 10px;
      padding: 9px 10px;
      border-radius: 6px;
      background: rgba(32,236,196,.12);
      color: #dffdf6;
      font-weight: 800;
      line-height: 1.45;
    }
    .championSkeleton { color: #cbe9e4; padding: 14px; font-weight: 800; }
    .school {
      display: flex; align-items: center; gap: 10px; padding: 10px 14px;
      background: rgba(255,255,255,.74); border: 3px solid rgba(19,33,28,.76); border-radius: 8px;
      font-weight: 700; white-space: nowrap;
      box-shadow: 6px 6px 0 rgba(31,138,112,.25);
      transform: rotate(1deg);
      font-family: var(--display-font);
    }
    .panda {
      width: 54px; height: 50px; border-radius: 48% 48% 44% 44%; background: #fff; border: 3px solid #1f2724;
      position: relative; box-shadow: inset 0 -7px 0 rgba(231,184,79,.12), 3px 3px 0 rgba(255,122,168,.22);
      flex: 0 0 auto;
      transform: rotate(-5deg);
      animation: pandaBob 2.8s ease-in-out infinite;
    }
    .panda:before, .panda:after {
      content: ""; position: absolute; width: 17px; height: 17px; background: #1f2724; border-radius: 50%; top: -9px;
      border: 2px solid #1f2724;
    }
    .panda:before { left: 3px; transform: rotate(-18deg); } .panda:after { right: 3px; transform: rotate(18deg); }
    .eye {
      position: absolute; width: 15px; height: 19px; background: #1f2724; border-radius: 50%; top: 14px;
    }
    .eye:after {
      content: ""; position: absolute; width: 4px; height: 4px; border-radius: 50%; background: #fff; top: 4px; left: 4px;
    }
    .eye.left { left: 9px; transform: rotate(20deg); } .eye.right { right: 9px; transform: rotate(-20deg); }
    .visor {
      position: absolute;
      left: 7px;
      top: 12px;
      width: 40px;
      height: 19px;
      border: 2px solid rgba(32,236,196,.95);
      border-radius: 14px;
      box-shadow: 0 0 8px rgba(32,236,196,.72), inset 0 0 8px rgba(108,198,255,.28);
      background: linear-gradient(90deg, rgba(108,198,255,.16), rgba(32,236,196,.08));
      mix-blend-mode: multiply;
    }
    .visor:after {
      content: "";
      position: absolute;
      left: 18px;
      top: -2px;
      width: 2px;
      height: 19px;
      background: rgba(32,236,196,.72);
    }
    .nose { position: absolute; left: 22px; top: 29px; width: 10px; height: 7px; background: #1f2724; border-radius: 50%; }
    .mouth {
      position: absolute; left: 25px; top: 35px; width: 10px; height: 7px;
      border-bottom: 3px solid #1f2724; border-radius: 0 0 10px 10px; transform: rotate(-8deg);
    }
    .blush {
      position: absolute; width: 9px; height: 5px; border-radius: 50%; background: rgba(255,122,168,.62); top: 31px;
    }
    .blush.left { left: 7px; } .blush.right { right: 7px; }
    .spark {
      position: absolute; right: -7px; top: 5px; width: 10px; height: 10px; background: var(--ginkgo);
      clip-path: polygon(50% 0, 62% 35%, 100% 50%, 62% 65%, 50% 100%, 38% 65%, 0 50%, 38% 35%);
      animation: sparkle 1.4s ease-in-out infinite;
    }
    .headset {
      position: absolute;
      left: -8px;
      right: -8px;
      top: 5px;
      height: 22px;
      border-top: 3px solid #1f2724;
      border-radius: 26px 26px 0 0;
    }
    .headset:before, .headset:after {
      content: "";
      position: absolute;
      top: 8px;
      width: 8px;
      height: 16px;
      border-radius: 6px;
      background: linear-gradient(180deg, #263932, #20ecc4);
      border: 2px solid #1f2724;
    }
    .headset:before { left: -1px; }
    .headset:after { right: -1px; }
    .batteryBadge {
      position: absolute;
      right: -10px;
      bottom: -6px;
      width: 19px;
      height: 12px;
      border: 2px solid #1f2724;
      border-radius: 3px;
      background: linear-gradient(90deg, #20ecc4 0 58%, #fff 58%);
      box-shadow: 0 0 8px rgba(32,236,196,.6);
    }
    .batteryBadge:after {
      content: "";
      position: absolute;
      right: -5px;
      top: 3px;
      width: 3px;
      height: 5px;
      background: #1f2724;
      border-radius: 0 2px 2px 0;
    }
    @keyframes pandaBob {
      0%, 100% { transform: translateY(0) rotate(-5deg); }
      50% { transform: translateY(-3px) rotate(3deg); }
    }
    @keyframes sparkle {
      0%, 100% { transform: scale(.75) rotate(0deg); opacity: .65; }
      50% { transform: scale(1.18) rotate(28deg); opacity: 1; }
    }
    main { display: grid; grid-template-columns: 360px 1fr; gap: 18px; margin-top: 18px; }
    section, .panel {
      background: var(--paper); border: 3px solid rgba(19,33,28,.78); border-radius: 8px;
      box-shadow: 8px 8px 0 rgba(31,138,112,.24), 0 18px 60px rgba(47, 74, 66, .13);
      backdrop-filter: blur(12px);
      position: relative;
      overflow: hidden;
    }
    section:before, .panel:before {
      content: "";
      position: absolute;
      inset: 0 0 auto 0;
      height: 7px;
      background: linear-gradient(90deg, var(--rose), var(--ginkgo), var(--sky), var(--jade));
    }
    .panel:first-child:after {
      content: "";
      position: absolute;
      inset: 42px 16px 18px 16px;
      pointer-events: none;
      opacity: .52;
      z-index: 0;
      background:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 360 430'%3E%3Cg fill='none' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='214' y='24' width='86' height='86' rx='14' fill='%23ffffff' fill-opacity='.28' stroke='%2320ecc4' stroke-width='5'/%3E%3Crect x='235' y='45' width='44' height='44' rx='8' fill='%2320ecc4' fill-opacity='.16' stroke='%231f8a70' stroke-width='4'/%3E%3Cpath d='M214 44 h-34 M214 67 h-44 M214 90 h-30 M300 44 h34 M300 67 h44 M300 90 h30 M234 24 v-28 M257 24 v-42 M280 24 v-30 M234 110 v34 M257 110 v48 M280 110 v30' stroke='%231f8a70' stroke-width='4' opacity='.64'/%3E%3Ccircle cx='170' cy='67' r='6' fill='%236cc6ff' stroke='none'/%3E%3Ccircle cx='344' cy='67' r='6' fill='%23e7b84f' stroke='none'/%3E%3Ccircle cx='257' cy='158' r='6' fill='%2320ecc4' stroke='none'/%3E%3Cpath d='M28 318 H116 V274 H188 V224 H270' stroke='%236cc6ff' stroke-width='4' opacity='.52'/%3E%3Cpath d='M40 376 H136 V346 H208 V382 H316' stroke='%2320ecc4' stroke-width='4' opacity='.48'/%3E%3Ccircle cx='116' cy='274' r='7' fill='%236cc6ff' stroke='none' opacity='.62'/%3E%3Ccircle cx='208' cy='382' r='7' fill='%2320ecc4' stroke='none' opacity='.62'/%3E%3Crect x='36' y='172' width='112' height='54' rx='10' fill='%23e7b84f' fill-opacity='.12' stroke='%23d8a930' stroke-width='4'/%3E%3Cpath d='M58 199 h66 M72 184 v30 M96 184 v30 M120 184 v30' stroke='%23d8a930' stroke-width='4' opacity='.72'/%3E%3Crect x='148' y='190' width='12' height='18' rx='3' fill='%23d8a930' opacity='.72'/%3E%3C/g%3E%3C/svg%3E"),
        linear-gradient(90deg, transparent 0 18%, rgba(32,236,196,.18) 18% 18.4%, transparent 18.4% 52%, rgba(108,198,255,.16) 52% 52.35%, transparent 52.35% 100%),
        linear-gradient(0deg, transparent 0 24%, rgba(32,236,196,.13) 24% 24.4%, transparent 24.4% 68%, rgba(231,184,79,.14) 68% 68.35%, transparent 68.35% 100%);
      background-repeat: no-repeat, repeat, repeat;
      background-size: 100% 100%, 120px 88px, 132px 96px;
      filter: blur(.08px) saturate(1.18);
      mask-image: linear-gradient(180deg, rgba(0,0,0,.28), rgba(0,0,0,.82) 36%, rgba(0,0,0,.34));
    }
    .panel:first-child {
      background:
        radial-gradient(circle at 78% 18%, rgba(32,236,196,.34), transparent 28%),
        radial-gradient(circle at 18% 86%, rgba(108,198,255,.22), transparent 34%),
        linear-gradient(135deg, rgba(14,54,64,.88), rgba(18,93,102,.66) 42%, rgba(232,255,249,.76)),
        repeating-linear-gradient(90deg, rgba(32,236,196,.12) 0 1px, transparent 1px 22px),
        repeating-linear-gradient(0deg, rgba(108,198,255,.1) 0 1px, transparent 1px 24px);
      color: #08231f;
    }
    .panel:first-child h2,
    .panel:first-child label {
      color: #ecfffb;
      text-shadow: 2px 2px 0 rgba(0,0,0,.28), 0 0 14px rgba(32,236,196,.42);
    }
    .panel:first-child .note,
    .panel:first-child .status {
      color: #264d47;
      font-weight: 700;
    }
    .panel:first-child input[type=file] {
      background: rgba(236,255,251,.88);
      border-color: rgba(32,236,196,.85);
      box-shadow: inset 0 0 18px rgba(32,236,196,.16);
    }
    .panel:nth-child(2):after {
      content: "";
      position: absolute;
      inset: 44px 18px 18px 18px;
      pointer-events: none;
      opacity: .46;
      z-index: 0;
      background:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 820 430'%3E%3Cg fill='none' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='470' y='36' width='230' height='100' rx='18' fill='%23ffffff' fill-opacity='.22' stroke='%231f8a70' stroke-width='7'/%3E%3Crect x='700' y='72' width='20' height='30' rx='5' fill='%231f8a70' fill-opacity='.62' stroke='none'/%3E%3Cpath d='M506 86 H664 M526 60 V112 M562 60 V112 M598 60 V112 M634 60 V112' stroke='%2320ecc4' stroke-width='7' opacity='.72'/%3E%3Cpath d='M116 332 H242 C310 332 312 248 374 248 C438 248 430 184 506 184 H716' stroke='%2320ecc4' stroke-width='6' opacity='.58'/%3E%3Cpath d='M108 354 H264 C336 354 348 290 408 290 C484 290 492 224 566 224 H744' stroke='%236cc6ff' stroke-width='5' opacity='.5'/%3E%3Ccircle cx='242' cy='332' r='9' fill='%2320ecc4' stroke='none' opacity='.74'/%3E%3Ccircle cx='506' cy='184' r='9' fill='%23e7b84f' stroke='none' opacity='.74'/%3E%3Ccircle cx='566' cy='224' r='8' fill='%236cc6ff' stroke='none' opacity='.68'/%3E%3Crect x='68' y='54' width='190' height='112' rx='16' fill='%23e7b84f' fill-opacity='.13' stroke='%23d8a930' stroke-width='6'/%3E%3Cpath d='M98 90 H226 M98 130 H226 M124 72 V148 M164 72 V148 M204 72 V148' stroke='%23d8a930' stroke-width='6' opacity='.72'/%3E%3Crect x='258' y='94' width='18' height='34' rx='5' fill='%23d8a930' opacity='.64'/%3E%3Cpath d='M312 82 C360 36 432 36 480 82 M308 128 C370 166 434 166 496 128' stroke='%236cc6ff' stroke-width='5' opacity='.38'/%3E%3Cpath d='M40 214 H164 V188 H254 V212 H346' stroke='%231f8a70' stroke-width='5' opacity='.42'/%3E%3Cpath d='M676 292 h42 m-21 -21 v42' stroke='%2320ecc4' stroke-width='7' opacity='.66'/%3E%3Cpath d='M714 332 h48' stroke='%23ff7aa8' stroke-width='7' opacity='.56'/%3E%3C/g%3E%3C/svg%3E"),
        radial-gradient(circle at 68% 22%, rgba(32,236,196,.18), transparent 20%),
        radial-gradient(circle at 22% 74%, rgba(231,184,79,.16), transparent 24%);
      background-repeat: no-repeat, no-repeat, no-repeat;
      background-size: 100% 100%, 420px 260px, 360px 240px;
      background-position: center, right 20px top 10px, left 10px bottom 20px;
      filter: blur(.06px) saturate(1.22);
      mask-image: linear-gradient(180deg, rgba(0,0,0,.26), rgba(0,0,0,.72) 30%, rgba(0,0,0,.32));
    }
    .panel:nth-child(2) {
      background:
        radial-gradient(circle at 82% 18%, rgba(231,184,79,.25), transparent 26%),
        radial-gradient(circle at 18% 84%, rgba(32,236,196,.26), transparent 32%),
        linear-gradient(135deg, rgba(16,35,31,.9), rgba(28,92,72,.68) 48%, rgba(245,255,238,.8)),
        repeating-linear-gradient(90deg, rgba(32,236,196,.08) 0 1px, transparent 1px 26px),
        repeating-linear-gradient(0deg, rgba(231,184,79,.09) 0 1px, transparent 1px 28px);
      color: #0b2520;
    }
    .panel:nth-child(2) h2 {
      color: #f3fff2;
      text-shadow: 2px 2px 0 rgba(0,0,0,.3), 0 0 15px rgba(32,236,196,.36);
    }
    .panel:nth-child(2) .metric,
    .panel:nth-child(2) canvas,
    .panel:nth-child(2) table {
      background-color: rgba(255,255,255,.82);
      box-shadow: inset 0 0 20px rgba(32,236,196,.08);
    }
    .panel:nth-child(2) .warning {
      color: #6c4b00;
      font-weight: 800;
    }
    .comparePanel {
      grid-column: 1 / -1;
      margin-top: 18px;
      background:
        linear-gradient(110deg, rgba(9,30,34,.93), rgba(13,74,71,.9) 48%, rgba(22,49,70,.9)),
        repeating-linear-gradient(90deg, rgba(32,236,196,.08) 0 1px, transparent 1px 32px);
      color: #ebfffb;
    }
    .comparePanel:after {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      background:
        linear-gradient(90deg, transparent 0 18%, rgba(32,236,196,.1) 18% 18.2%, transparent 18.2%),
        radial-gradient(circle at 92% 14%, rgba(108,198,255,.2), transparent 21%);
    }
    .compareHead {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }
    .comparePanel h2 { color: #ecfffb; margin: 0; text-shadow: 0 0 17px rgba(32,236,196,.42); }
    .championBadge {
      border: 1px solid rgba(231,184,79,.7);
      color: #ffe49c;
      background: rgba(231,184,79,.12);
      border-radius: 6px;
      padding: 7px 10px;
      font: 700 12px var(--mono-font);
    }
    .compareUpload {
      display: grid;
      grid-template-columns: repeat(2, minmax(230px, 1fr)) auto;
      gap: 10px;
      align-items: end;
    }
    .compareUpload label { color: #d9fcf5; }
    .compareUpload input[type=file] {
      color: #d9fcf5;
      background: rgba(5,25,31,.32);
      border-color: rgba(32,236,196,.45);
    }
    .experimentGrid {
      display: grid;
      grid-template-columns: repeat(2, minmax(260px, 1fr));
      gap: 12px;
      margin-top: 16px;
    }
    .experimentCard {
      border: 1px solid rgba(32,236,196,.32);
      border-radius: 8px;
      padding: 13px;
      min-height: 128px;
      background: rgba(255,255,255,.08);
    }
    .experimentCard.winner {
      border-color: rgba(231,184,79,.9);
      box-shadow: inset 0 0 22px rgba(231,184,79,.13), 0 0 14px rgba(231,184,79,.12);
    }
    .experimentCard h3 {
      margin: 0 0 8px;
      color: #fff;
      font-size: 15px;
      font-family: var(--display-font);
    }
    .experimentScore { color: #ffe49c; font: 800 22px var(--mono-font); }
    .experimentMeasures {
      display: flex;
      gap: 14px;
      margin-top: 9px;
      color: #c4eae4;
      font-size: 12px;
    }
    .experimentMeasures strong { display: block; color: white; font: 700 17px var(--mono-font); }
    .comparisonView {
      display: grid;
      grid-template-columns: minmax(320px, 1fr) minmax(255px, .55fr);
      gap: 12px;
      margin-top: 12px;
    }
    .championPredict {
      display: grid;
      grid-template-columns: minmax(250px, 1fr) auto;
      align-items: end;
      gap: 10px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid rgba(32,236,196,.2);
    }
    .championPredict label { color: #d9fcf5; }
    .championPredict input[type=file] {
      color: #d9fcf5;
      background: rgba(5,25,31,.32);
      border-color: rgba(108,198,255,.48);
    }
    .comparePanel canvas {
      background: rgba(248,255,253,.96);
      height: 236px;
    }
    .artifactPanel {
      padding: 14px;
      border-radius: 8px;
      border: 1px solid rgba(108,198,255,.28);
      background: rgba(255,255,255,.07);
      color: #d9fcf5;
      line-height: 1.65;
      font-size: 13px;
    }
    .artifactPanel strong {
      display: block;
      color: #ffe49c;
      font-family: var(--display-font);
      font-size: 16px;
    }
    .artifactPanel code { color: #9ffbe9; word-break: break-all; }
    .compareNote { color: #b7d9d4; }
    .panel > * { position: relative; z-index: 1; }
    .panel { padding: 18px; }
    h2 { margin: 0 0 14px; font-size: 19px; text-shadow: 2px 2px 0 rgba(231,184,79,.2); font-family: var(--display-font); letter-spacing: .04em; }
    label { display: block; font-weight: 800; margin-bottom: 8px; font-family: var(--display-font); }
    input[type=file] {
      width: 100%; padding: 14px; background: #fff; border: 2px dashed rgba(31,138,112,.66); border-radius: 8px;
    }
    .splitUpload { display: grid; gap: 10px; }
    .datasetField {
      padding: 10px;
      border-radius: 8px;
      background: rgba(255,255,255,.44);
      border: 1px solid rgba(32,236,196,.2);
    }
    .datasetField label { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .roleTag {
      padding: 3px 7px;
      border: 1px solid rgba(32,236,196,.55);
      border-radius: 6px;
      color: #146855;
      font: 700 11px var(--mono-font);
    }
    .actions { display: flex; gap: 10px; margin-top: 14px; }
    button {
      border: 3px solid rgba(19,33,28,.82); border-radius: 8px; background: var(--jade); color: white; font-weight: 700;
      padding: 11px 14px; cursor: pointer; min-height: 42px;
      box-shadow: 4px 4px 0 rgba(19,33,28,.22);
      transition: transform .16s ease, box-shadow .16s ease, filter .16s ease;
      font-family: var(--display-font);
    }
    button:hover { transform: translate(-2px, -2px); box-shadow: 6px 6px 0 rgba(19,33,28,.2); filter: saturate(1.08); }
    button.secondary { background: linear-gradient(135deg, #263932, #485bff); }
    button:disabled { opacity: .55; cursor: wait; }
    .note { color: var(--muted); font-size: 13px; line-height: 1.65; margin-top: 12px; }
    .ginkgo-row { display: flex; gap: 8px; margin: 14px 0; }
    .leaf {
      width: 22px; height: 18px; background: var(--ginkgo); border-radius: 18px 18px 4px 18px;
      transform: rotate(-28deg); opacity: .86;
    }
    .metrics { display: grid; grid-template-columns: repeat(4, minmax(120px,1fr)); gap: 10px; }
    .metric { padding: 13px; border: 2px solid rgba(19,33,28,.18); border-radius: 8px; background: rgba(255,255,255,.72); font-family: var(--tech-font); }
    .metric strong { display: block; font-size: 22px; margin-top: 4px; font-family: var(--mono-font); letter-spacing: .03em; }
    .validationHeader {
      display: flex;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
      margin: 15px 0 9px;
      color: #f3fff2;
    }
    .validationHeader h3 { margin: 0; font-family: var(--display-font); font-size: 16px; }
    .metricStatus {
      padding: 5px 9px;
      border-radius: 6px;
      background: rgba(32,236,196,.18);
      border: 1px solid rgba(32,236,196,.38);
      font: 700 12px var(--mono-font);
    }
    .validationMetrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(105px, 1fr));
      gap: 8px;
    }
    .validationMetrics .metric { padding: 10px; font-size: 12px; }
    .validationMetrics .metric strong { font-size: 18px; }
    .metricNote {
      padding: 8px 10px;
      margin-top: 9px;
      border: 1px solid rgba(231,184,79,.4);
      border-radius: 6px;
      background: rgba(255,255,255,.7);
    }
    .formalEvaluation {
      margin-top: 11px;
      padding: 11px 12px;
      border-left: 4px solid #839690;
      background: rgba(255,255,255,.75);
      border-radius: 4px;
      color: #29423b;
    }
    .formalEvaluation strong { display: block; font-family: var(--display-font); margin-bottom: 4px; }
    .formalEvaluation.formal { border-left-color: #20a982; background: rgba(222,255,245,.86); }
    .formalEvaluation.auxiliary { border-left-color: var(--ginkgo); background: rgba(255,246,219,.9); }
    .assessmentGrid {
      display: grid;
      grid-template-columns: minmax(250px, 1.05fr) minmax(230px, .95fr);
      gap: 14px;
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid rgba(32,236,196,.27);
    }
    .assessmentGrid h3 {
      margin: 0 0 9px;
      color: #effffb;
      font: 700 15px var(--display-font);
    }
    .baselineRow, .credibilityItem {
      display: grid;
      align-items: center;
      gap: 7px;
      min-height: 42px;
      padding: 7px 8px;
      margin-bottom: 5px;
      border-bottom: 1px solid rgba(255,255,255,.22);
      background: rgba(255,255,255,.12);
      color: #effffb;
      font-size: 12px;
    }
    .baselineRow { grid-template-columns: minmax(110px, 1.15fr) repeat(2, minmax(62px, .65fr)) 40px; }
    .baselineRow.header { min-height: 28px; background: transparent; color: #b8dcd7; font: 700 11px var(--mono-font); }
    .baselineRow.best { border-left: 3px solid var(--ginkgo); }
    .baselineRow strong { font: 700 13px var(--mono-font); color: #fff; }
    .baselineRow.best strong:first-child { color: #ffe49c; }
    .credibilityItem { grid-template-columns: 35px minmax(105px, 1fr) 72px; }
    .grade {
      width: 28px;
      height: 28px;
      display: inline-grid;
      place-items: center;
      border-radius: 5px;
      color: #10251f;
      background: #d7e6e0;
      font: 800 16px var(--mono-font);
    }
    .grade.A { background: #6cf0c7; }
    .grade.B { background: #a5e9db; }
    .grade.C { background: #f5d06d; }
    .grade.D { background: #ebaaa0; }
    .credibilityItem small { color: #d1e6e1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .credibilityItem em { font-style: normal; color: #ffe49c; text-align: right; font: 700 11px var(--mono-font); }
    .referencePanel {
      grid-column: 1 / -1;
      margin-top: 18px;
      background:
        linear-gradient(118deg, rgba(246,255,249,.94), rgba(232,249,244,.91) 48%, rgba(255,247,218,.91)),
        repeating-linear-gradient(90deg, rgba(31,138,112,.05) 0 1px, transparent 1px 36px);
    }
    .referenceHead { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    .referenceBadge {
      padding: 6px 9px;
      border: 1px solid rgba(31,138,112,.4);
      border-radius: 6px;
      color: #146855;
      background: rgba(32,236,196,.11);
      font: 700 12px var(--mono-font);
    }
    .referenceForm {
      display: grid;
      grid-template-columns: minmax(290px, 1.35fr) minmax(155px, .46fr) minmax(155px, .48fr);
      gap: 12px;
      margin-top: 14px;
      align-items: start;
    }
    .referenceForm input[type=number], .referenceForm input[type=text] {
      width: 100%;
      min-height: 48px;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid rgba(31,138,112,.36);
      background: white;
      font: 600 14px var(--mono-font);
    }
    .referenceConfirm {
      display: flex;
      align-items: center;
      gap: 9px;
      margin: 14px 0 4px;
      color: #355b52;
      font-size: 13px;
      font-weight: 700;
    }
    .referenceConfirm input { width: 18px; height: 18px; accent-color: var(--jade); }
    .referenceResult {
      margin-top: 16px;
      display: grid;
      gap: 8px;
    }
    .generatedFile {
      display: grid;
      grid-template-columns: minmax(210px, 1fr) repeat(3, minmax(100px, .42fr)) auto;
      gap: 10px;
      align-items: center;
      min-height: 54px;
      padding: 9px 12px;
      border: 1px solid rgba(31,138,112,.2);
      border-radius: 7px;
      background: rgba(255,255,255,.76);
      font-size: 12px;
    }
    .generatedFile strong { font-family: var(--mono-font); word-break: break-word; }
    .generatedFile span { color: var(--muted); }
    .generatedFile span b { display: block; color: var(--ink); font: 700 14px var(--mono-font); }
    .downloadLink {
      padding: 9px 12px;
      border-radius: 6px;
      background: var(--jade);
      color: white;
      text-decoration: none;
      font-weight: 700;
      white-space: nowrap;
    }
    .physicsGrid {
      display: grid;
      grid-template-columns: repeat(4, minmax(120px, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .physicsCard {
      min-height: 82px;
      padding: 12px;
      border: 2px solid rgba(32,236,196,.24);
      border-radius: 8px;
      background:
        linear-gradient(135deg, rgba(255,255,255,.86), rgba(233,255,249,.76)),
        radial-gradient(circle at 88% 12%, rgba(32,236,196,.22), transparent 34%);
      box-shadow: inset 0 0 18px rgba(32,236,196,.08);
      font-family: var(--tech-font);
    }
    .physicsCard span {
      display: block;
      color: #41645d;
      font-size: 12px;
      font-weight: 800;
      letter-spacing: .04em;
    }
    .physicsCard strong {
      display: block;
      margin-top: 7px;
      color: #10251f;
      font-family: var(--mono-font);
      font-size: 18px;
      line-height: 1.25;
      word-break: break-word;
    }
    .physicsCard small {
      display: block;
      margin-top: 3px;
      color: #6b7c76;
      font-size: 11px;
    }
    .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    canvas { width: 100%; height: 260px; background: rgba(255,255,255,.76); border: 2px solid rgba(19,33,28,.18); border-radius: 8px; }
    table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; font-family: var(--tech-font); }
    th, td { padding: 10px 8px; border-bottom: 1px solid var(--line); text-align: left; }
    th { color: #36524a; background: rgba(231,184,79,.14); }
    .status { min-height: 24px; color: var(--muted); line-height: 1.6; }
    .warning { color: #8a5a00; }
    .loadingOverlay {
      position: fixed;
      inset: 0;
      z-index: 20;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      background:
        radial-gradient(circle at 50% 45%, rgba(255,255,255,.92), rgba(232,255,250,.78) 36%, rgba(10,30,38,.22)),
        linear-gradient(135deg, rgba(32,236,196,.24), rgba(108,198,255,.22), rgba(231,184,79,.2));
      backdrop-filter: blur(8px);
    }
    .loadingOverlay.active { display: flex; }
    .loadingCard {
      width: min(620px, 92vw);
      min-height: 300px;
      border: 4px solid rgba(19,33,28,.86);
      border-radius: 12px;
      background:
        linear-gradient(180deg, rgba(255,255,255,.92), rgba(245,255,252,.86)),
        repeating-linear-gradient(90deg, rgba(32,236,196,.08) 0 2px, transparent 2px 34px);
      box-shadow: 10px 10px 0 rgba(31,138,112,.28), 0 24px 70px rgba(19,33,28,.22);
      position: relative;
      overflow: hidden;
      padding: 28px;
      text-align: center;
    }
    .loadingCard:before {
      content: "";
      position: absolute;
      inset: 16px;
      border: 2px dashed rgba(31,138,112,.28);
      border-radius: 10px;
      pointer-events: none;
    }
    .runTrack {
      height: 118px;
      margin: 18px auto 10px;
      position: relative;
      overflow: hidden;
      border-bottom: 5px solid rgba(31,138,112,.42);
    }
    .runTrack:before {
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      bottom: 14px;
      height: 4px;
      background: repeating-linear-gradient(90deg, rgba(32,236,196,.9) 0 28px, transparent 28px 48px);
      animation: dashFlow .6s linear infinite;
    }
    .runnerPanda {
      position: absolute;
      left: 50%;
      bottom: 16px;
      width: 92px;
      height: 76px;
      transform: translateX(-50%);
      animation: pandaRunBounce .38s ease-in-out infinite;
    }
    .runnerBody {
      position: absolute;
      left: 22px;
      bottom: 0;
      width: 52px;
      height: 42px;
      border: 4px solid #1f2724;
      border-radius: 46% 46% 42% 42%;
      background: #fff;
      box-shadow: inset 0 -8px 0 rgba(32,236,196,.18);
    }
    .runnerFace {
      position: absolute;
      left: 19px;
      top: 0;
      width: 58px;
      height: 54px;
      border: 4px solid #1f2724;
      border-radius: 48%;
      background: #fff;
      box-shadow: 3px 3px 0 rgba(255,122,168,.22);
      animation: runnerMood 2.4s steps(4) infinite;
    }
    .runnerFace:before, .runnerFace:after {
      content: "";
      position: absolute;
      top: -12px;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      background: #1f2724;
    }
    .runnerFace:before { left: 5px; }
    .runnerFace:after { right: 5px; }
    .runnerEye {
      position: absolute;
      top: 18px;
      width: 14px;
      height: 16px;
      border-radius: 50%;
      background: #1f2724;
    }
    .runnerEye:after {
      content: "";
      position: absolute;
      top: 3px;
      left: 4px;
      width: 4px;
      height: 4px;
      border-radius: 50%;
      background: #fff;
    }
    .runnerEye.left { left: 10px; transform: rotate(18deg); }
    .runnerEye.right { right: 10px; transform: rotate(-18deg); }
    .runnerNose { position: absolute; left: 24px; top: 31px; width: 10px; height: 7px; border-radius: 50%; background: #1f2724; }
    .runnerMouth {
      position: absolute;
      left: 25px;
      top: 39px;
      width: 13px;
      height: 8px;
      border-bottom: 3px solid #1f2724;
      border-radius: 0 0 12px 12px;
      animation: mouthMood 2.4s steps(4) infinite;
    }
    .runnerVisor {
      position: absolute;
      left: 7px;
      top: 14px;
      width: 44px;
      height: 20px;
      border: 2px solid #20ecc4;
      border-radius: 14px;
      box-shadow: 0 0 10px rgba(32,236,196,.75);
      opacity: .82;
    }
    .runnerArm, .runnerLeg {
      position: absolute;
      background: #1f2724;
      border-radius: 999px;
      transform-origin: top center;
    }
    .runnerArm { width: 9px; height: 32px; top: 43px; animation: limbSwing .38s ease-in-out infinite; }
    .runnerArm.left { left: 18px; }
    .runnerArm.right { right: 14px; animation-delay: -.19s; }
    .runnerLeg { width: 10px; height: 30px; bottom: -18px; animation: limbSwing .38s ease-in-out infinite reverse; }
    .runnerLeg.left { left: 34px; }
    .runnerLeg.right { right: 28px; animation-delay: -.19s; }
    .loadingText {
      margin: 16px 0 8px;
      font-family: var(--display-font);
      font-size: clamp(22px, 4vw, 34px);
      font-weight: 900;
      color: #17362f;
      text-shadow: 3px 3px 0 rgba(231,184,79,.35), 0 0 18px rgba(32,236,196,.28);
    }
    .loadingSub {
      margin: 0;
      color: var(--muted);
      font-family: var(--mono-font);
      font-size: 13px;
      letter-spacing: .08em;
    }
    @keyframes dashFlow {
      to { background-position-x: -48px; }
    }
    @keyframes pandaRunBounce {
      0%, 100% { transform: translateX(-50%) translateY(0) rotate(-2deg); }
      50% { transform: translateX(-50%) translateY(-8px) rotate(3deg); }
    }
    @keyframes limbSwing {
      0%, 100% { transform: rotate(34deg); }
      50% { transform: rotate(-34deg); }
    }
    @keyframes runnerMood {
      0% { filter: none; }
      25% { filter: drop-shadow(0 0 5px rgba(32,236,196,.55)); }
      50% { filter: drop-shadow(0 0 5px rgba(231,184,79,.55)); }
      75% { filter: drop-shadow(0 0 5px rgba(255,122,168,.45)); }
      100% { filter: none; }
    }
    @keyframes mouthMood {
      0% { width: 13px; border-radius: 0 0 12px 12px; transform: rotate(0); }
      25% { width: 9px; border-radius: 50%; transform: rotate(12deg); }
      50% { width: 16px; border-radius: 0 0 14px 14px; transform: rotate(-8deg); }
      75% { width: 11px; border-radius: 50%; transform: rotate(0); }
      100% { width: 13px; border-radius: 0 0 12px 12px; transform: rotate(0); }
    }
    @media (max-width: 900px) {
      header, main { grid-template-columns: 1fr; }
      .metrics, .validationMetrics, .charts, .physicsGrid, .compareUpload, .experimentGrid, .comparisonView, .championPredict, .assessmentGrid, .referenceForm, .generatedFile, .championSummaryGrid, .championAudit, .championTop { grid-template-columns: 1fr; }
      .championState { justify-self: start; }
      .school { width: fit-content; }
    }
  </style>
</head>
<body>
  <div id="loadingOverlay" class="loadingOverlay" aria-live="polite" aria-hidden="true">
    <div class="loadingCard">
      <div class="runTrack">
        <div class="runnerPanda">
          <span class="runnerBody"></span>
          <span class="runnerArm left"></span>
          <span class="runnerArm right"></span>
          <span class="runnerLeg left"></span>
          <span class="runnerLeg right"></span>
          <span class="runnerFace">
            <span class="runnerVisor"></span>
            <span class="runnerEye left"></span>
            <span class="runnerEye right"></span>
            <span class="runnerNose"></span>
            <span class="runnerMouth"></span>
          </span>
        </div>
      </div>
      <p class="loadingText">再等一哈儿，数据马上出到起！</p>
      <p class="loadingSub">LSTM ENERGY CORE IS RUNNING...</p>
    </div>
  </div>
  <svg class="techOverlay" viewBox="0 0 1440 900" preserveAspectRatio="none" aria-hidden="true">
    <defs>
      <linearGradient id="batteryGlow" x1="0" x2="1">
        <stop offset="0" stop-color="#20ecc4" stop-opacity=".24"/>
        <stop offset=".55" stop-color="#6cc6ff" stop-opacity=".16"/>
        <stop offset="1" stop-color="#e7b84f" stop-opacity=".22"/>
      </linearGradient>
    </defs>
    <g fill="none" stroke-linecap="round" stroke-linejoin="round">
      <path d="M-40 160 H160 V104 H312 V206 H472" stroke="#20ecc4" stroke-width="3" opacity=".22"/>
      <path d="M1010 92 H1160 V146 H1330 V116 H1480" stroke="#6cc6ff" stroke-width="3" opacity=".2"/>
      <path d="M116 760 H286 V704 H462 V746 H620" stroke="#20ecc4" stroke-width="3" opacity=".18"/>
      <path d="M874 742 H1038 V680 H1194 V716 H1450" stroke="#e7b84f" stroke-width="3" opacity=".2"/>
      <circle cx="160" cy="104" r="8" fill="#20ecc4" opacity=".28"/>
      <circle cx="312" cy="206" r="7" fill="#6cc6ff" opacity=".24"/>
      <circle cx="1160" cy="146" r="8" fill="#6cc6ff" opacity=".24"/>
      <circle cx="1194" cy="716" r="8" fill="#e7b84f" opacity=".26"/>
    </g>
    <g opacity=".24">
      <rect x="70" y="438" width="130" height="64" rx="10" fill="url(#batteryGlow)" stroke="#1f8a70" stroke-width="4"/>
      <rect x="200" y="458" width="14" height="24" rx="3" fill="#1f8a70"/>
      <path d="M96 470 H174 M110 452 V488 M134 452 V488 M158 452 V488" stroke="#1f8a70" stroke-width="4" stroke-linecap="round"/>
      <rect x="1215" y="320" width="138" height="68" rx="10" fill="url(#batteryGlow)" stroke="#1f8a70" stroke-width="4"/>
      <rect x="1353" y="342" width="15" height="24" rx="3" fill="#1f8a70"/>
      <path d="M1242 354 H1320 M1258 338 V374 M1284 338 V374 M1310 338 V374" stroke="#1f8a70" stroke-width="4" stroke-linecap="round"/>
    </g>
  </svg>
  <canvas id="leavesLayer" aria-hidden="true"></canvas>
  <svg class="landscape" viewBox="0 0 1440 420" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 310 C180 250 260 290 390 238 C520 184 650 212 790 160 C940 105 1100 148 1440 70 L1440 420 L0 420 Z" fill="#b8d9c9"/>
    <path d="M0 350 L130 285 L210 350 Z M980 350 L1110 218 L1240 350 Z" fill="#91b7ac"/>
    <path d="M570 350 C590 270 666 270 686 350 Z" fill="#577c75"/>
    <path d="M600 350 L600 255 L660 255 L660 350 Z" fill="#456962"/>
    <path d="M610 255 C620 222 640 222 650 255 Z" fill="#456962"/>
    <path d="M350 350 C405 248 485 248 540 350" fill="none" stroke="#456962" stroke-width="18"/>
    <path d="M0 350 H1440 V420 H0 Z" fill="#d8c27a"/>
  </svg>
  <div class="wrap">
    <header>
      <div>
        <h1>混动汽车磷酸铁锂电池 SOC / SOH 预测</h1>
        <p class="tagline">面向SOC和SOH预测的MVP：请上传XLSX,CSV或MAT文件形式数据</p>
        <a class="devLogLink" href="/development-log">查看优化建议与开发日志 &gt;</a>
      </div>
      <div class="school"><span class="panda"><span class="headset"></span><span class="visor"></span><span class="eye left"></span><span class="eye right"></span><span class="nose"></span><span class="mouth"></span><span class="blush left"></span><span class="blush right"></span><span class="spark"></span><span class="batteryBadge"></span></span>泥电新能源弱智实验平台</div>
    </header>
    <section id="championOverview" class="championOverview" aria-live="polite">
      <div class="championSkeleton">正在读取当前冠军模型摘要...</div>
    </section>
    <main>
      <section class="panel">
        <h2>数据接入</h2>
        <form id="uploadForm">
          <div class="splitUpload">
            <div class="datasetField">
              <label for="train_files">训练集 <span class="roleTag">FIT MODEL</span></label>
              <input id="train_files" name="train_files" type="file" multiple required accept=".xlsx,.xls,.xlsm,.csv,.mat" />
            </div>
            <div class="datasetField">
              <label for="validation_files">验证集 <span class="roleTag">METRICS ONLY</span></label>
              <input id="validation_files" name="validation_files" type="file" multiple accept=".xlsx,.xls,.xlsm,.csv,.mat" />
            </div>
            <div class="datasetField">
              <label for="prediction_files">预测集 <span class="roleTag">INFERENCE ONLY</span></label>
              <input id="prediction_files" name="prediction_files" type="file" multiple accept=".xlsx,.xls,.xlsm,.csv,.mat" />
            </div>
          </div>
          <div class="actions">
            <button id="runUpload" type="submit">训练、验证并预测</button>
            <button id="runDefault" class="secondary" type="button">运行分区演示样例</button>
          </div>
        </form>
        <div class="ginkgo-row"><i class="leaf"></i><i class="leaf"></i><i class="leaf"></i><i class="leaf"></i></div>
        <p class="note">训练集仅用于拟合参数，验证集仅用于计算 MAE、RMSE 与 R²，预测集不参与训练或标定。文件名包含类似 <b>50SOC</b> 时可作为 SOC 检验标签；SOH 可结合容量 Q、额定容量、循环容量或内阻数据进行估计。</p>
        <p id="status" class="status">准备就绪。</p>
      </section>
      <section class="panel">
        <h2>预测看板</h2>
        <div class="metrics">
          <div class="metric">训练窗口<strong id="mSamples">--</strong></div>
          <div class="metric">验证窗口<strong id="mValidationSamples">--</strong></div>
          <div class="metric">平均 SOC 预测<strong id="mSoc">--</strong></div>
          <div class="metric">平均 SOH 预测<strong id="mSoh">--</strong></div>
        </div>
        <div class="validationHeader">
          <h3>独立验证指标</h3>
          <span id="metricStatus" class="metricStatus">等待验证集</span>
        </div>
        <div class="validationMetrics">
          <div class="metric">SOC MAE<strong id="socMae">--</strong></div>
          <div class="metric">SOC RMSE<strong id="socRmse">--</strong></div>
          <div class="metric">SOC R²<strong id="socR2">--</strong></div>
          <div class="metric">SOC 最大误差<strong id="socMaxError">--</strong></div>
          <div class="metric">SOH MAE<strong id="sohMae">--</strong></div>
          <div class="metric">SOH RMSE<strong id="sohRmse">--</strong></div>
          <div class="metric">SOH R²<strong id="sohR2">--</strong></div>
          <div class="metric">SOH 最大误差<strong id="sohMaxError">--</strong></div>
        </div>
        <div id="metricNote" class="metricNote note">上传独立验证集后显示正式检验指标。</div>
        <div id="formalEvaluation" class="formalEvaluation waiting">
          <strong>等待独立验证集</strong>
          <span>系统将在标签检查后确认指标是否可以用于正式实验报告。</span>
        </div>
        <div class="assessmentGrid">
          <div>
            <h3>基线模型对比 / 同一验证集</h3>
            <div class="baselineRow header"><span>MODEL</span><span>SOC RMSE</span><span>SOH RMSE</span><span>选优</span></div>
            <div id="baselineRows"><div class="baselineRow"><span>等待训练结果</span><strong>--</strong><strong>--</strong><span></span></div></div>
          </div>
          <div>
            <h3>标签可信度 / 验证数据</h3>
            <div id="credibilityRows"><div class="credibilityItem"><span class="grade D">-</span><small>等待验证文件</small><em>--</em></div></div>
          </div>
        </div>
        <div id="physicsGrid" class="physicsGrid"></div>
        <div class="charts">
          <canvas id="traceChart" width="640" height="300"></canvas>
          <canvas id="predChart" width="640" height="300"></canvas>
        </div>
        <div id="sohNote" class="note warning"></div>
        <table>
          <thead><tr><th>文件</th><th>行数</th><th>SOC 标签</th><th>SOC 预测</th><th>SOH 预测</th><th>电压范围</th><th>电流/载荷范围</th><th>温度范围</th><th>容量 Q 范围</th><th>估算 SOC</th></tr></thead>
          <tbody id="rows"></tbody>
        </table>
      </section>
      <section class="panel referencePanel">
        <div class="referenceHead">
          <h2>参考标签生成器</h2>
          <span class="referenceBadge">FORMAL VALIDATION PREP</span>
        </div>
        <p class="note">将一次完整参考充电或放电轨迹转换为带 <b>soc_raw_pct</b> 与 <b>soh_raw_pct</b> 的正式验证 CSV。SOC 使用容量进度生成；SOH 依赖初始健康容量 <b>Q_BOL</b>。</p>
        <form id="referenceLabelForm">
          <div class="referenceForm">
            <div class="datasetField">
              <label for="reference_files">完整参考轨迹 <span class="roleTag">CSV / XLSX / MAT</span></label>
              <input id="reference_files" name="reference_files" type="file" multiple required accept=".xlsx,.xls,.xlsm,.csv,.mat" />
            </div>
            <div>
              <label for="bol_capacity_ah">Q_BOL / Ah</label>
              <input id="bol_capacity_ah" name="bol_capacity_ah" type="number" min="0.001" step="0.001" placeholder="例：1.100" required />
            </div>
            <div>
              <label for="cycle_index">循环编号</label>
              <input id="cycle_index" name="cycle_index" type="text" placeholder="例：RPT_300" />
            </div>
          </div>
          <label class="referenceConfirm" for="complete_reference_confirmed">
            <input id="complete_reference_confirmed" name="complete_reference_confirmed" type="checkbox" value="yes" required />
            我确认上传文件来自一次完整参考充/放电测试，Q_BOL 来自初始容量测定。
          </label>
          <div class="actions">
            <button type="submit">生成正式验证 CSV</button>
          </div>
        </form>
        <p id="referenceStatus" class="status">等待完整参考轨迹与容量基准。</p>
        <div id="referenceResult" class="referenceResult"></div>
      </section>
      <section class="panel comparePanel">
        <div class="compareHead">
          <h2>双向交叉检验实验台</h2>
          <span id="championBadge" class="championBadge">CHAMPION MODEL / 待运行</span>
        </div>
        <form id="comparisonForm" class="compareUpload">
          <div>
            <label for="group_a">A 组数据</label>
            <input id="group_a" name="group_a" type="file" multiple required accept=".xlsx,.xls,.xlsm,.csv,.mat" />
          </div>
          <div>
            <label for="group_b">B 组数据</label>
            <input id="group_b" name="group_b" type="file" multiple required accept=".xlsx,.xls,.xlsm,.csv,.mat" />
          </div>
          <div class="actions">
            <button type="submit">双向检验并保存冠军</button>
            <button id="runFinalPair" class="secondary" type="button">载入 finaldata 对比</button>
          </div>
        </form>
        <div id="experimentGrid" class="experimentGrid">
          <div class="experimentCard"><h3>A 组训练 / B 组检验</h3><span class="experimentScore">--</span></div>
          <div class="experimentCard"><h3>B 组训练 / A 组检验</h3><span class="experimentScore">--</span></div>
        </div>
        <div class="comparisonView">
          <canvas id="compareChart" width="760" height="280"></canvas>
          <div id="artifactPanel" class="artifactPanel">
            <strong>模型存储状态</strong>
            尚未选择冠军训练数据。
          </div>
        </div>
        <form id="championPredictForm" class="championPredict">
          <div>
            <label for="champion_prediction_files">冠军模型预测数据</label>
            <input id="champion_prediction_files" name="champion_prediction_files" type="file" multiple required accept=".xlsx,.xls,.xlsm,.csv,.mat" />
          </div>
          <button type="submit">调用冠军模型预测</button>
        </form>
        <p id="compareNote" class="note compareNote"></p>
      </section>
    </main>
  </div>
  <script>
    const leavesCanvas = document.getElementById('leavesLayer');
    const leavesCtx = leavesCanvas.getContext('2d');
    let leaves = [];
    function resizeLeaves() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      leavesCanvas.width = Math.floor(window.innerWidth * dpr);
      leavesCanvas.height = Math.floor(window.innerHeight * dpr);
      leavesCanvas.style.width = window.innerWidth + 'px';
      leavesCanvas.style.height = window.innerHeight + 'px';
      leavesCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const target = Math.min(80, Math.max(34, Math.floor(window.innerWidth / 18)));
      leaves = Array.from({ length: target }, (_, i) => makeLeaf(i, true));
    }
    function makeLeaf(i, scatter = false) {
      return {
        x: scatter ? Math.random() * window.innerWidth : -40 - Math.random() * 120,
        y: scatter ? Math.random() * window.innerHeight : -40 - Math.random() * 180,
        size: 10 + Math.random() * 16,
        speed: .45 + Math.random() * 1.25,
        drift: .45 + Math.random() * 1.6,
        spin: Math.random() * Math.PI * 2,
        spinSpeed: .012 + Math.random() * .036,
        hue: 42 + Math.random() * 18,
        alpha: .45 + Math.random() * .45,
        phase: Math.random() * Math.PI * 2
      };
    }
    function drawLeaf(leaf) {
      leavesCtx.save();
      leavesCtx.translate(leaf.x, leaf.y);
      leavesCtx.rotate(leaf.spin);
      leavesCtx.globalAlpha = leaf.alpha;
      const gradient = leavesCtx.createLinearGradient(-leaf.size, -leaf.size, leaf.size, leaf.size);
      gradient.addColorStop(0, `hsl(${leaf.hue}, 92%, 72%)`);
      gradient.addColorStop(1, `hsl(${leaf.hue - 10}, 84%, 48%)`);
      leavesCtx.fillStyle = gradient;
      leavesCtx.strokeStyle = 'rgba(122, 91, 18, .34)';
      leavesCtx.lineWidth = 1;
      leavesCtx.beginPath();
      leavesCtx.moveTo(0, leaf.size * .7);
      leavesCtx.bezierCurveTo(-leaf.size * 1.12, leaf.size * .12, -leaf.size * .82, -leaf.size * .82, 0, -leaf.size * .2);
      leavesCtx.bezierCurveTo(leaf.size * .82, -leaf.size * .82, leaf.size * 1.12, leaf.size * .12, 0, leaf.size * .7);
      leavesCtx.fill();
      leavesCtx.stroke();
      leavesCtx.beginPath();
      leavesCtx.moveTo(0, leaf.size * .72);
      leavesCtx.lineTo(0, -leaf.size * .16);
      leavesCtx.stroke();
      leavesCtx.restore();
    }
    function animateLeaves() {
      leavesCtx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      leaves.forEach((leaf, i) => {
        leaf.phase += .018;
        leaf.x += leaf.drift + Math.sin(leaf.phase) * .55;
        leaf.y += leaf.speed;
        leaf.spin += leaf.spinSpeed;
        if (leaf.y > window.innerHeight + 60 || leaf.x > window.innerWidth + 80) {
          leaves[i] = makeLeaf(i);
        } else {
          drawLeaf(leaf);
        }
      });
      requestAnimationFrame(animateLeaves);
    }
    window.addEventListener('resize', resizeLeaves);
    resizeLeaves();
    animateLeaves();

    const statusEl = document.getElementById('status');
    const rowsEl = document.getElementById('rows');
    const physicsGrid = document.getElementById('physicsGrid');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const referenceStatus = document.getElementById('referenceStatus');
    const referenceResult = document.getElementById('referenceResult');
    const fmt = (v, d=2) => v === null || v === undefined || Number.isNaN(v) ? '--' : Number(v).toFixed(d);
    const fmtDelta = (v, d=1) => v === null || v === undefined || Number.isNaN(v) ? '--' : (Number(v) >= 0 ? '+' : '') + Number(v).toFixed(d) + '%';

    async function loadChampionSummary() {
      try {
        const res = await fetch('/api/champion-summary');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '冠军摘要读取失败');
        renderChampionSummary(data);
      } catch (error) {
        document.getElementById('championOverview').innerHTML = `<div class="championSkeleton">冠军模型摘要暂不可用：${escapeHtml(error.message)}</div>`;
      }
    }

    function segmentLine(row) {
      if (!row) return '<div class="auditRow"><span>--</span><b>--</b><em>--</em></div>';
      const delta = row.rmse_improvement_pct;
      return `<div class="auditRow">
        <span>${escapeHtml(row.segment)}</span>
        <b>${fmt(row.candidate_rmse, 2)}%</b>
        <em>${delta === null || delta === undefined ? '--' : fmtDelta(delta, 1)}</em>
      </div>`;
    }

    function renderChampionSummary(data) {
      const root = document.getElementById('championOverview');
      if (!data.ready) {
        root.innerHTML = `<div class="championSkeleton">${escapeHtml(data.message || data.title || '等待冠军模型')}</div>`;
        return;
      }
      const overall = data.overall || {};
      const criteria = data.criteria || {};
      const socSegments = data.soc_segments || [];
      const sohSegments = data.soh_segments || [];
      const socFocus = socSegments.filter(row => ['20-40%', '40-60%', '60-80%'].includes(row.segment));
      const sohFocus = sohSegments.filter(row => ['50-60%', '70-80%'].includes(row.segment));
      const validationCount = (data.validation_files || []).length;
      const decision = criteria.decision || (criteria.passed ? '建议正式晋级为新冠军' : '继续观察');
      root.innerHTML = `
        <div class="championTop">
          <div>
            <span class="championKicker">CURRENT CHAMPION / A-GRADE AUDITED</span>
            <h2 class="championTitle">${escapeHtml(data.model_name)}</h2>
            <p class="championDesc">${escapeHtml(data.strategy || 'LSTM + Transformer ensemble')}。验证集只用于审核，不参与训练；SOH 使用 Second-Life 迁移校准，SOC 保持旧冠军以保护 LFP 平台区。</p>
          </div>
          <span class="championState">${escapeHtml(decision)}</span>
        </div>
        <div class="championSummaryGrid">
          <div class="championMetric"><span>综合 A 级 RMSE</span><strong>${fmt(overall.candidate_score, 3)}</strong><small>旧冠军 ${fmt(overall.old_score, 3)} / 改善 ${fmtDelta(overall.improvement_pct, 1)}</small></div>
          <div class="championMetric"><span>SOC RMSE</span><strong>${fmt(overall.candidate_soc_rmse, 2)}%</strong><small>保持旧冠军：${fmt(overall.old_soc_rmse, 2)}%</small></div>
          <div class="championMetric"><span>SOH RMSE</span><strong>${fmt(overall.candidate_soh_rmse, 2)}%</strong><small>旧冠军 ${fmt(overall.old_soh_rmse, 2)}%</small></div>
          <div class="championMetric"><span>A 级验证覆盖</span><strong>${data.window_count || '--'}</strong><small>${validationCount} 个文件 / 分段审核已归档</small></div>
        </div>
        <div class="championAudit">
          <div class="auditCard">
            <h3>SOC 平台区审核</h3>
            <div class="auditList">${socFocus.map(segmentLine).join('')}</div>
            <div class="auditDecision">20%-80% 平台区无新增退化，SOC 输出暂不做迁移覆盖。</div>
          </div>
          <div class="auditCard">
            <h3>SOH 衰减区审核</h3>
            <div class="auditList">${sohFocus.map(segmentLine).join('')}</div>
            <div class="auditDecision">50%-60% 与 70%-80% 衰减段均明显改善，可支撑当前冠军晋级。</div>
          </div>
        </div>`;
    }

    function setLoading(active) {
      loadingOverlay.classList.toggle('active', active);
      loadingOverlay.setAttribute('aria-hidden', active ? 'false' : 'true');
    }

    async function run(url, options) {
      statusEl.textContent = '正在按照训练、验证、预测分区运行 SOC/SOH 模型，请稍候...';
      setLoading(true);
      document.querySelectorAll('button').forEach(b => b.disabled = true);
      try {
        const res = await fetch(url, options);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '请求失败');
        render(data);
        const logText = data.training_log?.event_id ? ` 已归档 ${data.training_log.event_id}。` : '';
        statusEl.textContent = (data.validation_metrics ? '训练完成，独立验证指标与预测结果已刷新。' : '预测完成，已刷新结果。') + logText;
        await new Promise(resolve => setTimeout(resolve, 420));
      } catch (err) {
        statusEl.textContent = '处理失败：' + err.message;
      } finally {
        setLoading(false);
        document.querySelectorAll('button').forEach(b => b.disabled = false);
      }
    }

    document.getElementById('uploadForm').addEventListener('submit', (event) => {
      event.preventDefault();
      const fd = new FormData(event.currentTarget);
      run('/api/predict', { method: 'POST', body: fd });
    });
    document.getElementById('runDefault').addEventListener('click', () => run('/api/default', { method: 'POST' }));
    document.getElementById('comparisonForm').addEventListener('submit', (event) => {
      event.preventDefault();
      runComparison('/api/compare', { method: 'POST', body: new FormData(event.currentTarget) });
    });
    document.getElementById('runFinalPair').addEventListener('click', () => runComparison('/api/finaldata-comparison', { method: 'POST' }));
    document.getElementById('championPredictForm').addEventListener('submit', (event) => {
      event.preventDefault();
      runChampionPrediction(new FormData(event.currentTarget));
    });
    document.getElementById('referenceLabelForm').addEventListener('submit', async (event) => {
      event.preventDefault();
      referenceStatus.textContent = '正在核验参考轨迹并生成 SOC / SOH 正式标签...';
      referenceResult.innerHTML = '';
      setLoading(true);
      document.querySelectorAll('button').forEach(button => button.disabled = true);
      try {
        const response = await fetch('/api/reference-labels', { method: 'POST', body: new FormData(event.currentTarget) });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || '标签生成失败');
        referenceStatus.textContent = data.note;
        referenceResult.innerHTML = data.results.map(item => `
          <div class="generatedFile">
            <strong>${escapeHtml(item.output_name)}</strong>
            <span>模式<b>${escapeHtml(item.operation_mode)}</b></span>
            <span>容量 / SOH<b>${fmt(item.measured_cycle_capacity_ah, 3)} Ah / ${fmt(item.soh_raw_pct, 2)}%</b></span>
            <span>SOC 端点<b>${fmt(item.soc_start_pct, 1)}% -> ${fmt(item.soc_end_pct, 1)}%</b></span>
            <a class="downloadLink" href="${escapeHtml(item.download_url)}">下载 CSV</a>
          </div>`).join('');
      } catch (error) {
        referenceStatus.textContent = '生成失败：' + error.message;
      } finally {
        setLoading(false);
        document.querySelectorAll('button').forEach(button => button.disabled = false);
      }
    });

    async function runComparison(url, options) {
      statusEl.textContent = '正在执行两种训练方向并选择冠军模型，请稍候...';
      setLoading(true);
      document.querySelectorAll('button').forEach(b => b.disabled = true);
      try {
        const res = await fetch(url, options);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '对比实验失败');
        renderComparison(data);
        render(data.champion.result);
        loadChampionSummary();
        const logText = data.training_log?.event_id ? ` 日志编号：${data.training_log.event_id}。` : '';
        statusEl.textContent = '双向检验完成，冠军训练数据与模型权重已经保存。' + logText;
        await new Promise(resolve => setTimeout(resolve, 420));
      } catch (err) {
        statusEl.textContent = '处理失败：' + err.message;
      } finally {
        setLoading(false);
        document.querySelectorAll('button').forEach(b => b.disabled = false);
      }
    }
    async function runChampionPrediction(body) {
      statusEl.textContent = '正在载入冠军模型并推理新数据...';
      setLoading(true);
      document.querySelectorAll('button').forEach(b => b.disabled = true);
      try {
        const res = await fetch('/api/champion-predict', { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '冠军模型推理失败');
        render(data);
        statusEl.textContent = '冠军模型推理完成，本次未重新训练。';
      } catch (err) {
        statusEl.textContent = '处理失败：' + err.message;
      } finally {
        setLoading(false);
        document.querySelectorAll('button').forEach(b => b.disabled = false);
      }
    }

    function render(data) {
      const preds = data.predictions || [];
      document.getElementById('mSamples').textContent = data.training_samples || '--';
      document.getElementById('mValidationSamples').textContent = data.validation_samples || '--';
      const socs = preds.map(p => p.soc_pred).filter(v => v != null);
      const sohs = preds.map(p => p.soh_pred).filter(v => v != null);
      document.getElementById('mSoc').textContent = socs.length ? fmt(avg(socs), 1) + '%' : '--';
      document.getElementById('mSoh').textContent = sohs.length ? fmt(avg(sohs), 1) + '%' : '--';
      document.getElementById('sohNote').textContent = data.soh_note || '';
      renderValidationMetrics(data);
      renderAssessment(data);
      renderPhysics(preds);
      rowsEl.innerHTML = preds.map(p => `<tr>
        <td>${escapeHtml(p.name)}</td><td>${p.rows}</td><td>${fmt(p.soc_label, 1)}%</td>
        <td>${fmt(p.soc_pred, 1)}%</td><td>${fmt(p.soh_pred, 1)}%</td>
        <td>${fmt(p.voltage_min, 3)} - ${fmt(p.voltage_max, 3)} V</td>
        <td>${fmt(p.current_min, 3)} - ${fmt(p.current_max, 3)} A</td>
        <td>${fmt(p.temp_min, 1)} - ${fmt(p.temp_max, 1)} C</td>
        <td>${fmt(p.charge_min, 3)} - ${fmt(p.charge_max, 3)} Ah</td>
        <td>${fmt(p.soc_estimated_start, 1)}% - ${fmt(p.soc_estimated_end, 1)}%</td>
      </tr>`).join('');
      drawTrace(preds[0]);
      drawPreds(preds);
    }
    function renderValidationMetrics(data) {
      const metrics = data.validation_metrics;
      const status = document.getElementById('metricStatus');
      const note = document.getElementById('metricNote');
      const values = metrics ? {
        socMae: metrics.soc.mae, socRmse: metrics.soc.rmse, socR2: metrics.soc.r2,
        socMaxError: metrics.soc.max_abs_error,
        sohMae: metrics.soh.mae, sohRmse: metrics.soh.rmse, sohR2: metrics.soh.r2,
        sohMaxError: metrics.soh.max_abs_error
      } : {};
      ['socMae', 'socRmse', 'socMaxError', 'sohMae', 'sohRmse', 'sohMaxError'].forEach(id => {
        document.getElementById(id).textContent = values[id] == null ? '--' : fmt(values[id], 2) + '%';
      });
      ['socR2', 'sohR2'].forEach(id => {
        document.getElementById(id).textContent = values[id] == null ? '--' : fmt(values[id], 3);
      });
      if (!metrics) {
        status.textContent = '等待验证集';
        note.textContent = '上传独立验证集后显示 MAE、RMSE、R² 与最大误差。';
        return;
      }
      status.textContent = metrics.scope.formal_ready ? '正式验证就绪' : '代理校验';
      const split = data.split_info || {};
      note.textContent = `训练 ${split.train_files || 0} 个文件，验证 ${split.validation_files || 0} 个文件，预测 ${split.prediction_files || 0} 个文件。${data.metric_note || ''}`;
    }
    function renderAssessment(data) {
      const formal = data.formal_evaluation || {
        state: 'waiting',
        title: '等待独立验证集',
        message: '提供标注验证数据后，系统将判定指标能否进入正式实验报告。'
      };
      const banner = document.getElementById('formalEvaluation');
      banner.className = `formalEvaluation ${formal.state}`;
      banner.innerHTML = `<strong>${escapeHtml(formal.title)}</strong><span>${escapeHtml(formal.message)}</span>`;

      const baselines = data.baseline_comparison || [];
      document.getElementById('baselineRows').innerHTML = baselines.length ? baselines.map(item => {
        const soc = item.metrics.soc.rmse;
        const soh = item.metrics.soh.rmse;
        return `<div class="baselineRow ${item.best ? 'best' : ''}">
          <strong>${escapeHtml(item.model)}</strong>
          <span>${soc == null ? '--' : fmt(soc, 2) + '%'}</span>
          <span>${soh == null ? '--' : fmt(soh, 2) + '%'}</span>
          <span>${item.best ? 'BEST' : ''}</span>
        </div>`;
      }).join('') : '<div class="baselineRow"><span>等待训练结果</span><strong>--</strong><strong>--</strong><span></span></div>';

      const labels = (data.label_credibility?.records || []).filter(item => item.role === 'validation');
      document.getElementById('credibilityRows').innerHTML = labels.length ? labels.map(item => `
        <div class="credibilityItem" title="${escapeHtml(item.note)}">
          <span class="grade ${item.grade}">${item.grade}</span>
          <small>${escapeHtml(item.name)}</small>
          <em>${escapeHtml(item.title)}</em>
        </div>`).join('') : '<div class="credibilityItem"><span class="grade D">-</span><small>等待验证文件</small><em>--</em></div>';
    }
    function renderComparison(data) {
      const winner = data.champion;
      const cards = data.experiments || [];
      document.getElementById('championBadge').textContent = `CHAMPION / ${winner.label} / ${fmt(winner.score, 2)}`;
      document.getElementById('experimentGrid').innerHTML = cards.map((experiment, index) => {
        const m = experiment.result.validation_metrics;
        return `<div class="experimentCard ${index === winner.index ? 'winner' : ''}">
          <h3>${escapeHtml(experiment.label)} ${index === winner.index ? '/ 已入模' : ''}</h3>
          <div class="experimentScore">${fmt(experiment.score, 2)} <small>综合 RMSE</small></div>
          <div class="experimentMeasures">
            <span>SOC RMSE<strong>${fmt(m.soc.rmse, 2)}%</strong></span>
            <span>SOH RMSE<strong>${fmt(m.soh.rmse, 2)}%</strong></span>
            <span>窗口<strong>${experiment.result.validation_samples}</strong></span>
          </div>
        </div>`;
      }).join('');
      const artifact = winner.artifact || {};
      const log = data.training_log || {};
      document.getElementById('artifactPanel').innerHTML = `<strong>冠军模型已固化</strong>
        训练来源：${winner.train_sources.map(escapeHtml).join(', ')}<br>
        检验来源：${winner.validation_sources.map(escapeHtml).join(', ')}<br>
        权重文件：<code>${escapeHtml(artifact.weights_path || '--')}</code><br>
        数据快照：<code>${escapeHtml((artifact.training_files || []).join(', ') || '--')}</code><br>
        训练日志：<code>${escapeHtml(log.docx_path || '--')}</code><br>
        PNG 图组：<code>${escapeHtml((log.figures || []).join(', ') || '--')}</code>`;
      document.getElementById('compareNote').textContent = data.note || '';
      drawComparison(cards, winner.index);
    }
    function avg(arr) { return arr.reduce((a,b) => a + b, 0) / arr.length; }
    function minOf(arr, key) { const vals = arr.map(p => p[key]).filter(v => v != null && !Number.isNaN(v)); return vals.length ? Math.min(...vals) : null; }
    function maxOf(arr, key) { const vals = arr.map(p => p[key]).filter(v => v != null && !Number.isNaN(v)); return vals.length ? Math.max(...vals) : null; }
    function avgOf(arr, key) { const vals = arr.map(p => p[key]).filter(v => v != null && !Number.isNaN(v)); return vals.length ? avg(vals) : null; }
    function rangeText(items, minKey, maxKey, unit, digits=2) {
      const low = minOf(items, minKey), high = maxOf(items, maxKey);
      return low == null || high == null ? '--' : `${fmt(low, digits)} - ${fmt(high, digits)} ${unit}`;
    }
    function renderPhysics(preds) {
      if (!preds.length) {
        physicsGrid.innerHTML = '';
        return;
      }
      const totalRows = preds.reduce((sum, p) => sum + (p.rows || 0), 0);
      const cards = [
        ['测试文件', `${preds.length} 个`, `${totalRows} 行数据`],
        ['电压 V', rangeText(preds, 'voltage_min', 'voltage_max', 'V', 3), '模型核心输入'],
        ['电流/载荷 I', rangeText(preds, 'current_min', 'current_max', 'A', 3), '由电流列或容量变化估算'],
        ['温度 T', rangeText(preds, 'temp_min', 'temp_max', 'C', 1), '热状态辅助特征'],
        ['容量 Q', rangeText(preds, 'charge_min', 'charge_max', 'Ah', 3), '充放电容量轨迹'],
        ['可用容量', `${fmt(avgOf(preds, 'usable_capacity_ah'), 3)} Ah`, '用于 SOH 容量指数'],
        ['SOC 估算区间', `${fmt(avgOf(preds, 'soc_estimated_start'), 1)}% -> ${fmt(avgOf(preds, 'soc_estimated_end'), 1)}%`, '由 Q/V 曲线辅助校正'],
        ['SOC / SOH 预测', `${fmt(avgOf(preds, 'soc_pred'), 1)}% / ${fmt(avgOf(preds, 'soh_pred'), 1)}%`, '最终输出结果']
      ];
      physicsGrid.innerHTML = cards.map(([label, value, hint]) => `
        <div class="physicsCard"><span>${label}</span><strong>${value}</strong><small>${hint}</small></div>
      `).join('');
    }
    function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

    function drawAxes(ctx, w, h, title) {
      ctx.clearRect(0,0,w,h);
      ctx.fillStyle = '#fbfffb';
      ctx.fillRect(0,0,w,h);
      ctx.strokeStyle = 'rgba(19,33,28,.14)';
      ctx.lineWidth = 1;
      for (let i=1;i<5;i++) { ctx.beginPath(); ctx.moveTo(46, i*h/5); ctx.lineTo(w-16, i*h/5); ctx.stroke(); }
      ctx.fillStyle = '#13211c';
      ctx.font = '16px Microsoft YaHei, Arial';
      ctx.fillText(title, 16, 24);
    }
    function line(ctx, values, color, min, max, w, h) {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      values.forEach((v, i) => {
        const x = 48 + i * (w - 68) / Math.max(1, values.length - 1);
        const y = h - 34 - ((v - min) / Math.max(1e-6, max - min)) * (h - 72);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    function drawTrace(item) {
      const canvas = document.getElementById('traceChart'), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
      drawAxes(ctx, w, h, item ? '电压 / 温度序列：' + item.name.slice(0, 30) : '电压 / 温度序列');
      if (!item) return;
      const voltage = item.series.voltage_v, temp = item.series.temperature_c;
      line(ctx, voltage, '#1f8a70', Math.min(...voltage), Math.max(...voltage), w, h);
      line(ctx, temp, '#d79a22', Math.min(...temp), Math.max(...temp), w, h);
      ctx.fillStyle = '#1f8a70'; ctx.fillText('电压', 50, h - 12);
      ctx.fillStyle = '#d79a22'; ctx.fillText('温度', 104, h - 12);
    }
    function drawPreds(preds) {
      const canvas = document.getElementById('predChart'), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
      drawAxes(ctx, w, h, 'SOC / SOH 预测对比');
      if (!preds.length) return;
      const bw = Math.max(14, (w - 90) / preds.length / 3);
      preds.forEach((p, i) => {
        const x = 58 + i * (w - 90) / preds.length;
        const socH = (p.soc_pred || 0) / 100 * (h - 78);
        const sohH = (p.soh_pred || 0) / 110 * (h - 78);
        ctx.fillStyle = '#1f8a70'; ctx.fillRect(x, h - 34 - socH, bw, socH);
        ctx.fillStyle = '#e7b84f'; ctx.fillRect(x + bw + 3, h - 34 - sohH, bw, sohH);
      });
      ctx.fillStyle = '#1f8a70'; ctx.fillText('SOC', 50, h - 12);
      ctx.fillStyle = '#b27a11'; ctx.fillText('SOH', 104, h - 12);
    }
    function drawComparison(experiments, winnerIndex) {
      const canvas = document.getElementById('compareChart'), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
      drawAxes(ctx, w, h, '双向交叉检验 / 代理 RMSE 越低越好');
      if (!experiments.length) return;
      const values = experiments.flatMap(item => [item.result.validation_metrics.soc.rmse || 0, item.result.validation_metrics.soh.rmse || 0]);
      const ceiling = Math.max(...values, 1) * 1.18;
      experiments.forEach((item, i) => {
        const start = 92 + i * 292;
        const soc = item.result.validation_metrics.soc.rmse || 0;
        const soh = item.result.validation_metrics.soh.rmse || 0;
        [[soc, '#20b494', 'SOC'], [soh, '#e7b84f', 'SOH']].forEach(([value, color, name], j) => {
          const x = start + j * 68;
          const barH = Number(value) / ceiling * (h - 102);
          ctx.fillStyle = String(color);
          ctx.fillRect(x, h - 52 - barH, 48, barH);
          ctx.fillStyle = '#244a43';
          ctx.font = '12px Cascadia Mono, Consolas';
          ctx.fillText(`${fmt(value, 1)}%`, x, h - 60 - barH);
          ctx.fillText(String(name), x + 8, h - 34);
        });
        ctx.fillStyle = i === winnerIndex ? '#b27a11' : '#36524a';
        ctx.font = 'bold 13px Microsoft YaHei, Arial';
        ctx.fillText(i === winnerIndex ? `试验 ${i + 1} / 冠军` : `试验 ${i + 1}`, start, h - 10);
      });
    }
    loadChampionSummary();
  </script>
</body>
</html>"""


DEVELOPMENT_LOG_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SOC / SOH 模型优化开发日志</title>
  <style>
    :root {
      --ink: #16362f;
      --muted: #60766f;
      --jade: #1e816b;
      --gold: #dca83c;
      --paper: rgba(255, 255, 251, .9);
      --line: rgba(31, 100, 84, .16);
      --display: "YouYuan", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
      --mono: "Cascadia Mono", "Consolas", monospace;
      font-family: "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      background: #fbfaf4 url('/assets/development_log_background.png') center / cover fixed no-repeat;
    }
    body:before {
      content: "";
      position: fixed;
      inset: 0;
      z-index: -1;
      background: linear-gradient(90deg, rgba(255,255,248,.97) 0%, rgba(255,255,248,.9) 60%, rgba(255,255,248,.38) 100%);
    }
    .page { max-width: 1080px; margin: 0 auto; padding: 30px 28px 60px; }
    header { max-width: 760px; padding-bottom: 22px; border-bottom: 1px solid var(--line); }
    .back { color: var(--jade); text-decoration: none; font: 700 13px var(--mono); }
    h1 { margin: 19px 0 10px; font: 800 38px var(--display); letter-spacing: 0; }
    .subtitle { margin: 0; color: var(--muted); line-height: 1.7; }
    .stats { display: flex; gap: 26px; flex-wrap: wrap; margin-top: 25px; }
    .stat { min-width: 92px; color: var(--muted); font-size: 12px; }
    .stat strong { display: block; color: var(--ink); font: 800 26px var(--mono); }
    .layout { display: grid; grid-template-columns: minmax(330px, 1fr) 285px; gap: 36px; margin-top: 28px; align-items: start; }
    .filters { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 21px; }
    .filter {
      border: 1px solid rgba(30,129,107,.25);
      border-radius: 6px;
      background: rgba(255,255,251,.7);
      padding: 7px 11px;
      cursor: pointer;
      color: var(--jade);
      font-weight: 700;
    }
    .filter.active { background: var(--jade); border-color: var(--jade); color: white; }
    .day { margin: 0 0 25px; }
    .day h2 { display: flex; align-items: center; gap: 12px; margin: 0 0 11px; font: 800 16px var(--mono); color: var(--jade); }
    .day h2:after { content: ""; flex: 1; height: 1px; background: var(--line); }
    .entry {
      display: grid;
      grid-template-columns: 55px minmax(180px, 1fr);
      gap: 13px;
      padding: 11px 0;
      border-bottom: 1px dashed var(--line);
    }
    .priority {
      height: 31px;
      display: grid;
      place-items: center;
      border-radius: 5px;
      color: white;
      background: #89aaa1;
      font: 800 13px var(--mono);
    }
    .priority.P0 { background: #d46b57; }
    .priority.P1 { background: var(--gold); }
    .priority.P2 { background: #429b84; }
    .entry p { margin: 0 0 7px; line-height: 1.55; font-size: 14px; }
    .meta { display: flex; gap: 9px; flex-wrap: wrap; color: var(--muted); font-size: 11px; }
    .status { padding: 2px 6px; border-radius: 4px; background: rgba(30,129,107,.1); color: var(--jade); font-weight: 700; }
    aside {
      position: sticky;
      top: 26px;
      padding: 19px;
      border: 1px solid rgba(30,129,107,.19);
      border-radius: 8px;
      background: var(--paper);
      backdrop-filter: blur(5px);
    }
    aside h2 { margin: 0 0 5px; font: 800 18px var(--display); }
    aside p { margin: 0 0 16px; color: var(--muted); line-height: 1.55; font-size: 12px; }
    label { display: block; font-weight: 700; font-size: 12px; margin: 13px 0 6px; color: #36554d; }
    textarea, select {
      width: 100%;
      border: 1px solid rgba(30,129,107,.28);
      border-radius: 6px;
      background: #fffef8;
      color: var(--ink);
      padding: 9px;
      font: 13px/1.5 inherit;
    }
    textarea { min-height: 92px; resize: vertical; }
    .selects { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
    button[type=submit] {
      margin-top: 16px;
      width: 100%;
      min-height: 42px;
      border: 0;
      border-radius: 6px;
      background: var(--jade);
      color: white;
      cursor: pointer;
      font-weight: 700;
    }
    #formMessage { min-height: 20px; margin: 10px 0 0; color: var(--jade); font-size: 12px; }
    @media (max-width: 760px) {
      .page { padding: 22px 17px 42px; }
      h1 { font-size: 29px; }
      .layout { grid-template-columns: 1fr; }
      aside { position: static; order: -1; }
    }
  </style>
</head>
<body>
  <div class="page">
    <header>
      <a class="back" href="/">&lt; 返回 SOC / SOH 预测系统</a>
      <h1>模型优化开发日志</h1>
      <p class="subtitle">按生成时间沉淀训练结论与优化建议。训练日志自动提出的行动项会优先归档在这里，便于持续综合判断下一步实验方向。</p>
      <div class="stats">
        <div class="stat">累计建议<strong id="statTotal">--</strong></div>
        <div class="stat">P0 优先项<strong id="statUrgent">--</strong></div>
        <div class="stat">待推进<strong id="statOpen">--</strong></div>
        <div class="stat">训练生成<strong id="statGenerated">--</strong></div>
      </div>
    </header>
    <div class="layout">
      <main>
        <div class="filters" id="filters">
          <button class="filter active" data-filter="all">全部</button>
          <button class="filter" data-filter="P0">P0</button>
          <button class="filter" data-filter="标签与评价">标签评价</button>
          <button class="filter" data-filter="模型实验">模型实验</button>
          <button class="filter" data-filter="数据扩展">数据扩展</button>
        </div>
        <div id="timeline"></div>
      </main>
      <aside>
        <h2>记录新建议</h2>
        <p>新的思路先在这里落档，再进入训练安排和结果复核。</p>
        <form id="suggestionForm">
          <label for="suggestText">建议内容</label>
          <textarea id="suggestText" name="text" placeholder="例如：在 0°C 独立验证集比较融合权重稳定性。" required></textarea>
          <div class="selects">
            <div>
              <label for="suggestCategory">类别</label>
              <select id="suggestCategory" name="category">
                <option>标签与评价</option>
                <option>模型实验</option>
                <option>数据扩展</option>
                <option>数据治理</option>
                <option>工程管理</option>
              </select>
            </div>
            <div>
              <label for="suggestPriority">优先级</label>
              <select id="suggestPriority" name="priority">
                <option>P0</option><option selected>P1</option><option>P2</option><option>P3</option>
              </select>
            </div>
          </div>
          <button type="submit">保存到开发日志</button>
          <p id="formMessage"></p>
        </form>
      </aside>
    </div>
  </div>
  <script>
    const timeline = document.getElementById('timeline');
    let entries = [], activeFilter = 'all';
    const escapeHtml = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    const dateText = value => value.slice(0, 10);
    async function loadLog() {
      const response = await fetch('/api/development-log');
      const data = await response.json();
      entries = data.entries || [];
      document.getElementById('statTotal').textContent = data.stats.total;
      document.getElementById('statUrgent').textContent = data.stats.urgent;
      document.getElementById('statOpen').textContent = data.stats.open;
      document.getElementById('statGenerated').textContent = data.stats.training_generated;
      renderTimeline();
    }
    function renderTimeline() {
      const visible = entries.filter(entry => activeFilter === 'all' || entry.priority === activeFilter || entry.category === activeFilter);
      const grouped = visible.reduce((groups, entry) => {
        const date = dateText(entry.created_at);
        (groups[date] ||= []).push(entry);
        return groups;
      }, {});
      timeline.innerHTML = Object.keys(grouped).sort().reverse().map(date => `
        <section class="day"><h2>${escapeHtml(date)}</h2>${grouped[date].map(entry => `
          <article class="entry">
            <span class="priority ${escapeHtml(entry.priority)}">${escapeHtml(entry.priority)}</span>
            <div>
              <p>${escapeHtml(entry.text)}</p>
              <div class="meta"><span class="status">${escapeHtml(entry.status)}</span><span>${escapeHtml(entry.category)}</span><span>${escapeHtml(entry.source)}${entry.source_event_id ? ' / ' + escapeHtml(entry.source_event_id) : ''}</span></div>
            </div>
          </article>`).join('')}</section>`).join('') || '<p class="subtitle">当前筛选条件下暂无建议。</p>';
    }
    document.getElementById('filters').addEventListener('click', event => {
      if (!event.target.matches('.filter')) return;
      document.querySelectorAll('.filter').forEach(button => button.classList.remove('active'));
      event.target.classList.add('active');
      activeFilter = event.target.dataset.filter;
      renderTimeline();
    });
    document.getElementById('suggestionForm').addEventListener('submit', async event => {
      event.preventDefault();
      const form = new FormData(event.currentTarget);
      const response = await fetch('/api/development-log', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: form.get('text'), category: form.get('category'), priority: form.get('priority'), status: '待执行'})
      });
      const message = document.getElementById('formMessage');
      if (!response.ok) {
        const error = await response.json();
        message.textContent = error.error || '保存失败';
        return;
      }
      message.textContent = '建议已保存，并进入时间轴。';
      event.currentTarget.reset();
      await loadLog();
    });
    loadLog().catch(error => { timeline.textContent = '日志加载失败：' + error.message; });
  </script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(data, "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route == "/":
            self._send_bytes(HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if route == "/development-log":
            self._send_bytes(DEVELOPMENT_LOG_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if route == "/api/development-log":
            self._send_json(get_development_log())
            return
        if route == "/api/champion-summary":
            self._send_json(champion_summary_payload())
            return
        if route == "/assets/development_log_background.png":
            asset = ROOT_DIR / "assets" / "development_log_background.png"
            if asset.exists():
                self._send_bytes(asset.read_bytes(), "image/png")
                return
            self.send_error(404)
            return
        if route.startswith("/downloads/reference-labels/"):
            filename = Path(unquote(route.removeprefix("/downloads/reference-labels/"))).name
            target = REFERENCE_LABEL_DIR / filename
            if target.exists() and target.suffix.lower() == ".csv":
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)
            return
        self.send_error(404)

    def _store_uploads(self, temp_dir: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("上传请求必须使用 multipart/form-data。")
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        envelope = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
        )
        message = BytesParser(policy=email_policy).parsebytes(envelope)
        saved: dict[str, list[str]] = {}
        fields: dict[str, str] = {}
        for part in message.iter_parts():
            filename = part.get_filename()
            field_name = part.get_param("name", header="content-disposition")
            if not field_name:
                continue
            if not filename:
                fields[field_name] = str(part.get_content()).strip()
                continue
            suffix = Path(filename).suffix.lower()
            if suffix not in {".xlsx", ".xls", ".xlsm", ".csv", ".mat"}:
                raise ValueError(f"不支持的文件类型：{suffix}")
            group_dir = temp_dir / field_name
            group_dir.mkdir(parents=True, exist_ok=True)
            target = group_dir / (Path(filename).stem[:80] + suffix)
            target.write_bytes(part.get_payload(decode=True) or b"")
            saved.setdefault(field_name, []).append(str(target))
        return saved, fields

    def do_POST(self) -> None:
        try:
            if self.path == "/api/development-log":
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_length).decode("utf-8")) if content_length else {}
                self._send_json({"entry": save_development_suggestion(payload)}, status=201)
                return
            if self.path == "/api/default":
                train_paths, validation_paths, prediction_paths = default_partition()
                if not train_paths:
                    raise ValueError("没有找到默认 LFP 样例文件。")
                result = run_partitioned_pipeline(train_paths, validation_paths, prediction_paths)
                result["training_log"] = record_partitioned_training(
                    result, "内置分区演示训练", train_paths, validation_paths, prediction_paths
                )
                self._send_json(result)
                return
            if self.path == "/api/reference-labels":
                temp_dir = Path(tempfile.mkdtemp(prefix="lfp_reference_labels_"))
                uploads, fields = self._store_uploads(temp_dir)
                bol_value = fields.get("bol_capacity_ah", "").strip()
                if not bol_value:
                    raise ValueError("请输入初始参考容量 Q_BOL（Ah）。")
                result = export_reference_label_files(
                    uploads.get("reference_files", []),
                    float(bol_value),
                    cycle_index=fields.get("cycle_index", ""),
                    complete_reference_confirmed=fields.get("complete_reference_confirmed") == "yes",
                )
                self._send_json(result)
                return
            if self.path == "/api/finaldata-comparison":
                missing = [path for path in PAIR_DATA_FILES if not Path(path).exists()]
                if missing:
                    raise ValueError("未找到双向实验数据：" + "、".join(Path(path).name for path in missing))
                result = run_bidirectional_comparison([PAIR_DATA_FILES[0]], [PAIR_DATA_FILES[1]])
                result["training_log"] = record_comparison_training(result, "finaldata 双向代理一致性选优训练")
                self._send_json(result)
                return
            if self.path == "/api/compare":
                temp_dir = Path(tempfile.mkdtemp(prefix="lfp_comparison_"))
                uploads, _ = self._store_uploads(temp_dir)
                group_a = uploads.get("group_a", [])
                group_b = uploads.get("group_b", [])
                result = run_bidirectional_comparison(group_a, group_b)
                result["training_log"] = record_comparison_training(result, "用户上传数据双向选优训练")
                self._send_json(result)
                return
            if self.path == "/api/champion-predict":
                temp_dir = Path(tempfile.mkdtemp(prefix="lfp_champion_"))
                uploads, _ = self._store_uploads(temp_dir)
                prediction_paths = uploads.get("champion_prediction_files", [])
                self._send_json(run_champion_prediction(prediction_paths))
                return
            if self.path == "/api/predict":
                temp_dir = Path(tempfile.mkdtemp(prefix="lfp_mvp_"))
                uploads, _ = self._store_uploads(temp_dir)
                train_paths = uploads.get("train_files", [])
                validation_paths = uploads.get("validation_files", [])
                prediction_paths = uploads.get("prediction_files", [])
                if train_paths:
                    if not validation_paths and not prediction_paths:
                        raise ValueError("请至少提供验证集或预测集，以输出检验指标或预测结果。")
                    result = run_partitioned_pipeline(train_paths, validation_paths, prediction_paths)
                    result["training_log"] = record_partitioned_training(
                        result, "用户上传分区训练", train_paths, validation_paths, prediction_paths
                    )
                    self._send_json(result)
                    return
                legacy_paths = uploads.get("files", [])
                if not legacy_paths:
                    raise ValueError("请上传训练集，并可补充验证集与预测集文件。")
                result = run_pipeline(legacy_paths)
                result["training_log"] = record_partitioned_training(
                    result, "兼容模式单组训练", legacy_paths, [], legacy_paths
                )
                self._send_json(result)
                return
            self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main() -> None:
    port = int(os.environ.get("PORT", "8001"))
    if port == 8000 and os.environ.get("ALLOW_LEGACY_PORT") != "1":
        raise RuntimeError("端口 8000 已停用以避免访问旧版页面，请使用 http://127.0.0.1:8001/。")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"磷酸铁锂 SOC/SOH MVP 已启动：http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
