import asyncio
import json
import os
import numpy as np
import torch
from nats.aio.client import Client as NATS
import joblib
from ttf_student_model import TransModel
from scipy.signal import butter, filtfilt
import time
import struct

# ---------- Globals ----------
model = None
device = "cpu"
inertial_scaler = None  # loaded in initialize_model()

# ---------- Binary format ----------
MAGIC = b"SFN1"
BIN_VERSION = 1
SCALE = 1000.0
ACC_COUNT = 128 * 3  # accel only

# ---------- Helpers ----------
def compute_smv(acc_data):
    """
    acc_data: (T, 3) numpy array
    returns:  (T, 4) with SMV (zero-mean) in first column then original x,y,z
    """
    acc_array = np.asarray(acc_data)
    mean = np.mean(acc_array, axis=0, keepdims=True)            # (1, 3)
    zero_mean = acc_array - mean                                 # (T, 3)
    smv = np.sqrt(np.sum(zero_mean ** 2, axis=1, keepdims=True)) # (T, 1)
    return np.concatenate([smv, acc_array], axis=-1)             # (T, 4)

def handle_nan_and_scale(data_2d):
    """
    data_2d: (T, 3) array (x,y,z)
    - replace all-NaN columns with zeros
    - mean-impute NaNs per column
    - scale with inertial_scaler
    returns: (T, 3) scaled
    """
    data = np.asarray(data_2d, dtype=np.float32)
    if np.all(np.isnan(data), axis=0).any():
        data[:, np.all(np.isnan(data), axis=0)] = 0
    col_mean = np.nanmean(data, axis=0)
    nan_mask = np.isnan(data)
    data[nan_mask] = np.take(col_mean, np.where(nan_mask)[1])
    return inertial_scaler.transform(data)

# ---------- Model init ----------
def initialize_model():
    """
    Load PyTorch model (.pth) + scaler, set eval mode.
    """
    global model, inertial_scaler

    scaler_path = os.environ.get("SCALER_PATH", "scaler/inertial_scaler.pkl")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    inertial_scaler = joblib.load(scaler_path)

    model = TransModel(
        num_layers=2,
        norm_first=True,
        embed_dim=32,
        activation='relu',
        num_classes=1,
        acc_coords=3,
        acc_frames=128,
        mocap_frames=128,
        num_heads=4
    ).to(device)

    pth_path = os.environ.get("MODEL_PATH", "models/ttfstudent_35_kd.pth")
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Model weights .pth not found: {pth_path}")
    state_dict = torch.load(pth_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print("PyTorch model + scaler loaded and ready.")

# ---------- Payload parsing ----------
def parse_watch_payload_binary(byte_data: bytes) -> np.ndarray:
    """
    Binary SFN1 payload parser (accel-only).
    Returns:
      acc_128 (128,3) float32 (m/s^2)
    """
    # Minimum header size: 4+1+1+2+8+4+1 = 21 bytes
    if len(byte_data) < 21:
        raise ValueError(f"Binary payload too short: {len(byte_data)} bytes")
    if byte_data[:4] != MAGIC:
        raise ValueError("Bad magic; expected SFN1")

    version = byte_data[4]
    if version != BIN_VERSION:
        raise ValueError(f"Unsupported binary version: {version}")

    # flags = byte_data[5]
    # bytes 6..7 reserved
    # ts_millis = struct.unpack_from(">q", byte_data, 8)[0]
    # fs = struct.unpack_from(">f", byte_data, 16)[0]
    uuid_len = byte_data[20]
    off = 21 + uuid_len

    needed_bytes = ACC_COUNT * 2
    if len(byte_data) < off + needed_bytes:
        raise ValueError(f"Binary payload missing accel data: have={len(byte_data)-off}, need={needed_bytes}")

    acc_i16 = np.frombuffer(byte_data, dtype=">i2", count=ACC_COUNT, offset=off)
    acc = (acc_i16.astype(np.float32) / SCALE).reshape(128, 3)
    return acc

def parse_watch_payload_auto(byte_data: bytes) -> np.ndarray:
    """
    Backward compatible:
      - If starts with SFN1 -> parse binary
      - Else parse JSON (existing behavior)
    Returns:
      acc_xyz (T,3) float32
    """
    if byte_data[:4] == MAGIC:
        return parse_watch_payload_binary(byte_data)

    # ---- existing JSON behavior ----
    data_list = json.loads(byte_data.decode("utf-8"))
    arr = np.asarray(data_list, dtype=np.float32)

    # Accept (T, F) or (B, T, F)
    if arr.ndim == 3:
        acc_tf = arr[0]
    elif arr.ndim == 2:
        acc_tf = arr
    else:
        raise ValueError(f"Unexpected payload shape: {arr.shape}. Expected (B,T,F) or (T,F).")

    if acc_tf.shape[-1] < 3:
        raise ValueError(f"Expected at least 3 features (x,y,z), got {acc_tf.shape[-1]}")

    return acc_tf[..., :3]

# ---------- Payload processing ----------
def process_byte_data(byte_data: bytes) -> str:
    """
    Input:
      - Binary SFN1 accel-only (preferred)
      - OR JSON 3D array: shape (B,T,F) or (T,F), F=3
    Output: stringified float score
    """
    if model is None or inertial_scaler is None:
        raise RuntimeError("Model/scaler not initialized. Call initialize_model() first.")

    acc_xyz = parse_watch_payload_auto(byte_data)  # (T,3) or (128,3)

    # NaN handle + scale
    acc_normalized = handle_nan_and_scale(acc_xyz)
    acc_augmented = compute_smv(acc_normalized)  # (T,4)

    # ---- pad/trim to 128 frames ----
    TARGET_T = 128
    T = acc_augmented.shape[0]
    if T < TARGET_T:
        print(f"Traget shape is {T} which is less than expected target shape {TARGET_T}, so padding zeros")
        pad = np.zeros((TARGET_T - T, acc_augmented.shape[1]), dtype=acc_augmented.dtype)
        acc_augmented = np.vstack([acc_augmented, pad])
    elif T > TARGET_T:
        print(f"Traget shape is {T} which is more than expected target shape {TARGET_T}, so trimming to expected shape")
        acc_augmented = acc_augmented[:TARGET_T]
    # -------------------------------------

    # Tensorize
    input_tensor = torch.tensor(acc_augmented, dtype=torch.float32, device=device).unsqueeze(0).to('cpu')

    with torch.no_grad():
        out = model(input_tensor)
        if isinstance(out, tuple):
            out = out[0]
        logits = out.squeeze()
        prob = torch.sigmoid(logits).item()
        print("out prob: ",prob)

    return str(prob)

# ---------- NATS server ----------
async def run():
    nc = NATS()
    initialize_model()
    # ---- Warm-up to avoid first-call latency ----
    with torch.no_grad():
        dummy = torch.zeros((1, 128, 4), dtype=torch.float32)
        out = model(dummy)
        if isinstance(out, tuple):
            out = out[0]
        _ = torch.sigmoid(out)
    # --------------------------------------------

    print("Connecting to NATS server...")
    await nc.connect("nats://chocolatefrog@cssmartfall1.cose.txstate.edu:4224")
    print("Subscribed to 'm.*' topic.")

    async def message_handler(msg):
        try:
            start = time.perf_counter()
            result = process_byte_data(msg.data)
            dur_ms = (time.perf_counter() - start) * 1000
            print(f"model handler latency: {dur_ms:.1f} ms")
            await msg.respond(result.encode("utf8"))
        except Exception as e:
            print(f"Failed to process message on '{msg.subject}': {e}")
            await msg.respond(b"NaN")

    await nc.subscribe("m.*", cb=message_handler)

    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        await nc.drain()

if __name__ == "__main__":
    asyncio.run(run())
