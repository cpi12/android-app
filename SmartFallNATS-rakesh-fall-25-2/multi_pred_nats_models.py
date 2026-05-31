#!/usr/bin/env python3
"""
NATS worker that serves predictions for multiple personalized models.

Subjects:
    m.<uuid>

Model dirs:
    /home/su-kgv34/personalized_models/<uuid>/

Files:
    TFLite:
        /home/su-kgv34/personalized_models/<uuid>/<uuid>.tflite

    PyTorch:
        /home/su-kgv34/personalized_models/<uuid>/<uuid>_kd.pth

Fallback files:
    /home/su-kgv34/personalized_models/default/default.tflite
    /home/su-kgv34/personalized_models/default/default_kd.pth

Payload support:
    SFN1 v1:
        single accel-only window, shape [128][3]

    SFN1 v2:
        batch accel-only windows, shape [W][128][3]

    JSON fallback:
        [T][F] or [B][T][F], uses first 3 columns only

Batch inference behavior:
    For PTH models:
        - Batch windows are executed in parallel using ThreadPoolExecutor.
        - Low-movement windows are skipped and assigned LOW_MOVEMENT_SCORE.
        - The server returns one averaged probability for the full batch.

    For TFLite models:
        - Batch windows are processed sequentially.
        - A single tf.lite.Interpreter is not invoked in parallel for safety.

Run:
    export DEVICE=cpu
    export SCALER_PATH=scaler/inertial_scaler.pkl
    export BATCH_WORKERS=4

    python multi_pred_nats_models.py --model-type pth
    python multi_pred_nats_models.py --model-type tflite
"""

import argparse
import asyncio
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Callable, Tuple, List

import joblib
import numpy as np
import tensorflow as tf
import torch
from nats.aio.client import Client as NATS

from ttf_student_model import TransModel


# ------------------ Global state ------------------ #

MODEL_CACHE: Dict[str, Any] = {}

MODEL_ROOT = "/home/su-kgv34/personalized_models"

MODEL_TYPE: str = "pth"

device = torch.device(os.environ.get("DEVICE", "cpu"))

inertial_scaler = None


# ------------------ Binary format ------------------ #

MAGIC = b"SFN1"

BIN_VERSION_SINGLE = 1
BIN_VERSION_BATCH = 2

SCALE = 1000.0

# 128 samples * 3 accel axes
ACC_COUNT = 128 * 3


# ------------------ Runtime config ------------------ #

LOW_MOVEMENT_SCORE = float(os.environ.get("LOW_MOVEMENT_SCORE", "0.02"))

# Number of threads used to process windows inside one batch request.
# Recommended:
#   2 to 4 for small CPU machines
#   4 to 8 for stronger CPU machines
BATCH_WORKERS = int(os.environ.get("BATCH_WORKERS", "4"))

# Thread pool for parallel per-window inference inside one batch request.
# This is mainly used for PTH batch inference.
BATCH_EXECUTOR = ThreadPoolExecutor(max_workers=BATCH_WORKERS)


# ------------------ General helpers ------------------ #

def compute_smv(acc_data: np.ndarray) -> np.ndarray:
    """
    Compute Signal Magnitude Vector (SMV) and concatenate it with xyz.

    Input:
        acc_data:
            shape = (T, 3)

    Output:
        shape = (T, 4)
        columns = [SMV, x, y, z]

    Note:
        The SMV is computed from zero-mean accelerometer values.
        This follows the preprocessing style used by the student PTH model.
    """
    acc_array = np.asarray(acc_data, dtype=np.float32)

    mean = np.mean(acc_array, axis=0, keepdims=True)
    zero_mean = acc_array - mean

    smv = np.sqrt(np.sum(zero_mean ** 2, axis=1, keepdims=True))

    return np.concatenate([smv, acc_array], axis=-1)


def handle_nan_and_scale(data_2d: np.ndarray) -> np.ndarray:
    """
    Clean and scale one accelerometer window.

    Input:
        data_2d:
            shape = (T, 3)

    Steps:
        1. Convert to float32.
        2. Keep only x, y, z.
        3. Replace all-NaN columns with zeros.
        4. Mean-impute remaining NaNs per column.
        5. Apply the global inertial StandardScaler.

    Output:
        shape = (T, 3)
    """
    global inertial_scaler

    data = np.asarray(data_2d, dtype=np.float32)

    if data.ndim != 2:
        raise ValueError(f"Expected 2D accel data, got shape={data.shape}")

    if data.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns, got shape={data.shape}")

    data = data[:, :3]

    col_all_nan = np.all(np.isnan(data), axis=0)

    if np.any(col_all_nan):
        data[:, col_all_nan] = 0.0

    nan_mask = np.isnan(data)

    if np.any(nan_mask):
        col_mean = np.nanmean(data, axis=0)
        data[nan_mask] = np.take(col_mean, np.where(nan_mask)[1])

    if inertial_scaler is None:
        raise RuntimeError("inertial_scaler is not loaded")

    return inertial_scaler.transform(data)


def ensure_128x3(acc_xyz: np.ndarray) -> np.ndarray:
    """
    Ensure one accelerometer window is exactly [128][3].

    If longer than 128:
        Keep the first 128 samples.

    If shorter than 128:
        Pad zeros at the end.

    Input:
        acc_xyz:
            shape = [T][F], where F >= 3

    Output:
        shape = [128][3]
    """
    arr = np.asarray(acc_xyz, dtype=np.float32)

    if arr.ndim != 2:
        raise ValueError(f"Expected [T][F], got shape={arr.shape}")

    if arr.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns, got shape={arr.shape}")

    arr = arr[:, :3]

    target_t = 128
    t = arr.shape[0]

    if t == target_t:
        return arr

    if t > target_t:
        return arr[:target_t, :]

    pad = np.zeros((target_t - t, 3), dtype=np.float32)

    return np.vstack([arr, pad])


# ------------------ Payload parsing ------------------ #

def parse_payload_binary(byte_data: bytes) -> dict:
    """
    Parse SmartFall binary payload.

    Supported formats:
        SFN1 v1:
            Single accel-only window.

            Layout:
                MAGIC(4)
                VERSION(1)
                FLAGS(1)
                RESERVED(2)
                TS_MS(8)
                FS_HZ(4)
                UUID_LEN(1)
                UUID(uuid_len)
                ACC_INT16[128 * 3]

        SFN1 v2:
            Batch of accel-only windows.

            Layout:
                MAGIC(4)
                VERSION(1)
                FLAGS(1)
                RESERVED(2)
                TS_MS(8)
                FS_HZ(4)
                UUID_LEN(1)
                UUID(uuid_len)
                WINDOW_COUNT(1)
                LOW_MOVE_MASK(2)
                repeated WINDOW_COUNT times:
                    ACC_INT16[128 * 3]

    Returns:
        {
            "kind": "single" or "batch",
            "acc": np.ndarray,
            "window_count": int,
            "low_move_mask": int,
            "payload_uuid": str,
            "ts_millis": int,
            "fs_hz": float
        }
    """
    if len(byte_data) < 21:
        raise ValueError(f"Binary payload too short: {len(byte_data)} bytes")

    if byte_data[:4] != MAGIC:
        raise ValueError("Bad magic; expected SFN1")

    version = byte_data[4]

    ts_millis = struct.unpack_from(">q", byte_data, 8)[0]
    fs_hz = struct.unpack_from(">f", byte_data, 16)[0]
    uuid_len = byte_data[20]

    off = 21

    if len(byte_data) < off + uuid_len:
        raise ValueError("Binary payload missing UUID bytes")

    payload_uuid = byte_data[off:off + uuid_len].decode("utf-8", errors="ignore")
    off += uuid_len

    if version == BIN_VERSION_SINGLE:
        needed_bytes = ACC_COUNT * 2

        if len(byte_data) < off + needed_bytes:
            raise ValueError(
                f"Binary v1 missing accel data: have={len(byte_data) - off}, "
                f"need={needed_bytes}"
            )

        acc_i16 = np.frombuffer(
            byte_data,
            dtype=">i2",
            count=ACC_COUNT,
            offset=off
        )

        acc = (acc_i16.astype(np.float32) / SCALE).reshape(128, 3)

        return {
            "kind": "single",
            "acc": acc,
            "window_count": 1,
            "low_move_mask": 0,
            "payload_uuid": payload_uuid,
            "ts_millis": int(ts_millis),
            "fs_hz": float(fs_hz),
        }

    if version == BIN_VERSION_BATCH:
        if len(byte_data) < off + 3:
            raise ValueError("Binary v2 missing batch header")

        window_count = byte_data[off]
        off += 1

        low_move_mask = struct.unpack_from(">H", byte_data, off)[0]
        off += 2

        if window_count <= 0 or window_count > 16:
            raise ValueError(f"Invalid window_count={window_count}. Must be 1..16")

        per_window_bytes = ACC_COUNT * 2
        needed_bytes = window_count * per_window_bytes

        if len(byte_data) < off + needed_bytes:
            raise ValueError(
                f"Binary v2 missing accel batch data: have={len(byte_data) - off}, "
                f"need={needed_bytes}"
            )

        acc_batch = np.zeros((window_count, 128, 3), dtype=np.float32)

        for w in range(window_count):
            acc_i16 = np.frombuffer(
                byte_data,
                dtype=">i2",
                count=ACC_COUNT,
                offset=off
            )
            off += per_window_bytes

            acc_batch[w] = (acc_i16.astype(np.float32) / SCALE).reshape(128, 3)

        return {
            "kind": "batch",
            "acc": acc_batch,
            "window_count": int(window_count),
            "low_move_mask": int(low_move_mask),
            "payload_uuid": payload_uuid,
            "ts_millis": int(ts_millis),
            "fs_hz": float(fs_hz),
        }

    raise ValueError(f"Unsupported binary version: {version}")


def parse_payload_auto(byte_data: bytes) -> dict:
    """
    Backward-compatible payload parser.

    Binary:
        SFN1 v1 -> single window
        SFN1 v2 -> batch windows

    JSON:
        [T][F] or [B][T][F] -> single window

    For JSON input:
        Only the first 3 columns are used as accelerometer x, y, z.
    """
    if byte_data[:4] == MAGIC:
        return parse_payload_binary(byte_data)

    data_string = byte_data.decode("utf-8")
    data_list = json.loads(data_string)

    arr = np.asarray(data_list, dtype=np.float32)

    if arr.ndim == 3:
        acc_tf = arr[0]
    elif arr.ndim == 2:
        acc_tf = arr
    else:
        raise ValueError(
            f"Unexpected JSON payload shape: {arr.shape}. "
            "Expected [T][F] or [B][T][F]."
        )

    if acc_tf.shape[-1] < 3:
        raise ValueError(f"Expected at least 3 features, got {acc_tf.shape[-1]}")

    return {
        "kind": "single",
        "acc": ensure_128x3(acc_tf[..., :3]),
        "window_count": 1,
        "low_move_mask": 0,
        "payload_uuid": "",
        "ts_millis": 0,
        "fs_hz": 30.0,
    }


# ------------------ TFLite wrapper ------------------ #

class TFLiteModel:
    """
    Wrapper around a TensorFlow Lite interpreter with a .predict(np_array) API.

    Important:
        A single tf.lite.Interpreter object should not be invoked concurrently
        from multiple threads.

        Therefore, the TFLite batch path in this script is intentionally kept
        sequential. For true parallel TFLite inference, create one interpreter
        per worker/thread.
    """

    def __init__(self, model_path: str):
        print(f"[TFLiteModel] Loading TFLite model from: {model_path}")

        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        print("[TFLiteModel] Model loaded and tensors allocated.")

    def predict(self, np_array: np.ndarray) -> np.ndarray:
        input_info = self.input_details[0]

        x = np_array.astype(input_info["dtype"])

        # Add batch dimension if the model expects one.
        if x.ndim == len(input_info["shape"]) - 1:
            x = np.expand_dims(x, axis=0)

        self.interpreter.set_tensor(input_info["index"], x)
        self.interpreter.invoke()

        return self.interpreter.get_tensor(self.output_details[0]["index"])


# ------------------ UUID/model loading ------------------ #

def extract_uuid_from_subject(subject: str, prefix: str = "m.") -> str:
    """
    Extract UUID from NATS subject.

    Example:
        subject = "m.3d11b75c-7d46-4b35-8b13-30d7dbbb31eb"

        returns:
            "3d11b75c-7d46-4b35-8b13-30d7dbbb31eb"
    """
    if not subject.startswith(prefix):
        raise ValueError(f"Subject '{subject}' does not start with '{prefix}'")

    rest = subject[len(prefix):]

    return rest.split(".", 1)[0]


def initialize_pth_infrastructure() -> None:
    """
    Load global scaler once for all PTH models.

    The PTH model path is per UUID, but the scaler is shared.
    """
    global inertial_scaler

    scaler_path = os.environ.get("SCALER_PATH", "scaler/inertial_scaler.pkl")

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

    inertial_scaler = joblib.load(scaler_path)

    print(f"[PTH] inertial_scaler loaded from {scaler_path}")
    print(f"[PTH] Using device: {device}")


def get_or_load_tflite_model(uuid: str) -> TFLiteModel:
    """
    Load and cache one TFLite model for a UUID.

    Primary path:
        <MODEL_ROOT>/<uuid>/<uuid>.tflite

    Fallback path:
        <MODEL_ROOT>/default/default.tflite
    """
    if uuid in MODEL_CACHE:
        return MODEL_CACHE[uuid]

    filename = f"{uuid}.tflite"
    model_dir = os.path.join(MODEL_ROOT, uuid)
    model_path = os.path.join(model_dir, filename)

    if not os.path.exists(model_path):
        filename = "default.tflite"
        model_dir = os.path.join(MODEL_ROOT, "default")
        model_path = os.path.join(model_dir, filename)

        print(
            f"[TFLite] Model not found for uuid={uuid}. "
            f"Loading default model: {model_path}"
        )

    model = TFLiteModel(model_path)

    MODEL_CACHE[uuid] = model

    print(f"[TFLite] Model for uuid={uuid} cached.")

    return model


def get_or_load_pth_model(uuid: str) -> torch.nn.Module:
    """
    Load and cache one PyTorch model for a UUID.

    Primary path:
        <MODEL_ROOT>/<uuid>/<uuid>_kd.pth

    Fallback path:
        <MODEL_ROOT>/default/default_kd.pth

    Architecture:
        TransModel
    """
    global inertial_scaler

    if inertial_scaler is None:
        initialize_pth_infrastructure()

    if uuid in MODEL_CACHE:
        return MODEL_CACHE[uuid]

    filename = f"{uuid}_kd.pth"
    model_dir = os.path.join(MODEL_ROOT, uuid)
    model_path = os.path.join(model_dir, filename)

    if not os.path.exists(model_path):
        filename = "default_kd.pth"
        model_dir = os.path.join(MODEL_ROOT, "default")
        model_path = os.path.join(model_dir, filename)

        print(
            f"[PTH] Model not found for uuid={uuid}. "
            f"Loading default model: {model_path}"
        )

    model = TransModel(
        num_layers=2,
        norm_first=True,
        embed_dim=32,
        activation="relu",
        num_classes=1,
        acc_coords=3,
        acc_frames=128,
        mocap_frames=128,
        num_heads=4,
    ).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    MODEL_CACHE[uuid] = model

    print(f"[PTH] Model for uuid={uuid} loaded from {model_path} and cached.")

    return model


# ------------------ Prediction helpers ------------------ #

def predict_one_tflite(model: TFLiteModel, acc_xyz: np.ndarray) -> float:
    """
    Run one accel-only window through a TFLite model.

    Input:
        acc_xyz:
            shape = [128][3] or compatible [T][F]

    Output:
        scalar probability as float
    """
    acc_xyz = ensure_128x3(acc_xyz)

    np_array = np.expand_dims(
        np.asarray(acc_xyz, dtype=np.float32),
        axis=0
    )

    output_data = model.predict(np_array)

    return float(np.asarray(output_data).reshape(-1)[0])


def predict_one_pth(model: torch.nn.Module, acc_xyz: np.ndarray) -> float:
    """
    Run one accel-only window through the PyTorch model.

    Pipeline:
        [128][3] raw accel
            -> NaN handling
            -> global scaler
            -> SMV + xyz, shape [128][4]
            -> TransModel
            -> sigmoid probability

    Input:
        acc_xyz:
            shape = [128][3] or compatible [T][F]

    Output:
        scalar probability as float
    """
    if model is None:
        raise RuntimeError("PTH model is None")

    acc_xyz = ensure_128x3(acc_xyz)

    acc_normalized = handle_nan_and_scale(acc_xyz)
    acc_augmented = compute_smv(acc_normalized)

    input_tensor = torch.tensor(
        acc_augmented,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    with torch.no_grad():
        out = model(input_tensor)

        if isinstance(out, tuple):
            out = out[0]

        logits = out.squeeze()
        prob = torch.sigmoid(logits).item()

    return float(prob)


# ------------------ Batch parallel helper ------------------ #

def run_batch_parallel(
        acc_batch: np.ndarray,
        window_count: int,
        low_move_mask: int,
        predict_fn: Callable[[np.ndarray], float],
) -> Tuple[float, List[float]]:
    """
    Run non-low-movement windows in parallel and keep original window order.

    Input:
        acc_batch:
            shape = [W][128][3]

        window_count:
            number of windows in the batch

        low_move_mask:
            bit i = 1 means window i is low movement

        predict_fn:
            function that receives one window [128][3]
            and returns a scalar probability

    Behavior:
        - Low-movement windows are not submitted to the executor.
        - Non-low-movement windows are processed in parallel.
        - Failed windows receive 0.0 as a fallback.
        - Output probabilities remain aligned to original window order.

    Output:
        avg_prob:
            average probability across all W windows

        probs:
            list of per-window probabilities
    """
    probs = [LOW_MOVEMENT_SCORE] * window_count
    futures = {}

    for w in range(window_count):
        if (low_move_mask >> w) & 1:
            probs[w] = LOW_MOVEMENT_SCORE
        else:
            future = BATCH_EXECUTOR.submit(predict_fn, acc_batch[w])
            futures[future] = w

    for future in as_completed(futures):
        w = futures[future]

        try:
            probs[w] = float(future.result())
        except Exception as e:
            print(f"[BatchParallel] Window {w} failed: {e}")
            probs[w] = 0.0

    avg_prob = float(np.mean(probs)) if probs else 0.0

    return avg_prob, probs


# ------------------ Per-model-type processing ------------------ #

def process_byte_data_tflite(model: TFLiteModel, byte_data: bytes) -> str:
    """
    Process single or batch payload with TFLite model.

    Note:
        Batch execution is intentionally sequential for TFLite.

        Reason:
            A single tf.lite.Interpreter should not be invoked concurrently
            from multiple threads.

        If true parallel TFLite inference is required later:
            Create one interpreter per worker and assign each worker its own
            interpreter instance.
    """
    parsed = parse_payload_auto(byte_data)

    if parsed["kind"] == "single":
        prob = predict_one_tflite(model, parsed["acc"])

        print(f"[TFLite] single prob: {prob}")

        return str(prob)

    acc_batch = parsed["acc"]
    window_count = parsed["window_count"]
    low_move_mask = parsed["low_move_mask"]

    probs = []

    for w in range(window_count):
        if (low_move_mask >> w) & 1:
            probs.append(LOW_MOVEMENT_SCORE)
        else:
            probs.append(predict_one_tflite(model, acc_batch[w]))

    avg_prob = float(np.mean(probs)) if probs else 0.0

    print(
        f"[TFLite] batch avg prob: {avg_prob} | "
        f"W={window_count} | "
        f"low_move_mask={low_move_mask} | "
        f"probs={probs} | "
        f"mode=sequential"
    )

    return str(avg_prob)


def process_byte_data_pth(model: torch.nn.Module, byte_data: bytes) -> str:
    """
    Process single or batch payload with PTH model.

    Single payload:
        - Run one window directly.
        - Return one probability.

    Batch payload:
        - Parse W windows.
        - Skip low-movement windows using LOW_MOVEMENT_SCORE.
        - Run remaining windows in parallel using BATCH_EXECUTOR.
        - Average all W probabilities.
        - Return one probability to the watch.
    """
    parsed = parse_payload_auto(byte_data)

    if parsed["kind"] == "single":
        prob = predict_one_pth(model, parsed["acc"])

        print(f"[PTH] single prob: {prob}")

        return str(prob)

    acc_batch = parsed["acc"]
    window_count = parsed["window_count"]
    low_move_mask = parsed["low_move_mask"]

    avg_prob, probs = run_batch_parallel(
        acc_batch=acc_batch,
        window_count=window_count,
        low_move_mask=low_move_mask,
        predict_fn=lambda one_window: predict_one_pth(model, one_window),
    )

    print(
        f"[PTH] batch avg prob: {avg_prob} | "
        f"W={window_count} | "
        f"workers={BATCH_WORKERS} | "
        f"low_move_mask={low_move_mask} | "
        f"probs={probs} | "
        f"mode=parallel"
    )

    return str(avg_prob)


# ------------------ NATS worker ------------------ #

async def run(nats_url: str, subject_pattern: str = "m.*") -> None:
    """
    Start NATS request-reply worker.

    Subscribes to:
        m.*

    For each request:
        1. Extract UUID from subject.
        2. Load cached model for UUID.
        3. Parse payload.
        4. Run single or batch inference.
        5. Respond with one float probability.
    """
    nc = NATS()

    async def error_cb(e):
        print(f"[NATS error] {e}")

    print(f"[NATS] Connecting to {nats_url} ...")

    await nc.connect(nats_url, error_cb=error_cb)

    print("[NATS] Connected.")
    print(f"[NATS] Subscribing to '{subject_pattern}' ...")

    async def message_handler(msg):
        subject = msg.subject
        data = msg.data

        try:
            uuid = extract_uuid_from_subject(subject, prefix="m.")

            print(
                f"[NATS] Received message on '{subject}', "
                f"uuid={uuid}, bytes={len(data)}"
            )

            if MODEL_TYPE == "pth":
                model = get_or_load_pth_model(uuid)

                # Run full payload processing outside the event loop.
                # Inside process_byte_data_pth, batch windows are executed
                # in parallel using BATCH_EXECUTOR.
                result = await asyncio.to_thread(
                    process_byte_data_pth,
                    model,
                    data
                )

            elif MODEL_TYPE == "tflite":
                model = get_or_load_tflite_model(uuid)

                # TFLite processing is moved outside the event loop,
                # but windows inside one batch remain sequential for
                # interpreter safety.
                result = await asyncio.to_thread(
                    process_byte_data_tflite,
                    model,
                    data
                )

            else:
                raise ValueError(f"Unsupported MODEL_TYPE={MODEL_TYPE}")

            await msg.respond(result.encode("utf8"))

            print(f"[NATS] Responded to '{subject}' with {result}")

        except Exception as e:
            print(f"[NATS] Failed to process message on '{subject}': {e}")

            try:
                await msg.respond(b"0.0")
            except Exception as respond_error:
                print(f"[NATS] Failed to send fallback response: {respond_error}")

    await nc.subscribe(subject_pattern, cb=message_handler)

    try:
        while True:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        print("[NATS] KeyboardInterrupt, draining...")

    finally:
        print("[NATS] Draining connection...")
        await nc.drain()
        print("[NATS] Disconnected.")


# ------------------ CLI entry ------------------ #

def main() -> None:
    """
    Command-line entry point.

    Examples:
        python multi_pred_nats_models.py --model-type pth

        python multi_pred_nats_models.py --model-type tflite

        python multi_pred_nats_models.py \
            --model-type pth \
            --models-root /home/su-kgv34/personalized_models \
            --subject "m.*"
    """
    global MODEL_TYPE
    global MODEL_ROOT

    parser = argparse.ArgumentParser(
        description="Multi-user SmartFall prediction server over NATS."
    )

    parser.add_argument(
        "--model-type",
        choices=["tflite", "pth"],
        required=True,
        help="Type of personalized model files to load: 'tflite' or 'pth'.",
    )

    parser.add_argument(
        "--nats-url",
        default=os.getenv(
            "NATS_URL",
            "nats://chocolatefrog@cssmartfall1.cose.txstate.edu:4224"
        ),
        help="NATS server URL.",
    )

    parser.add_argument(
        "--models-root",
        default=MODEL_ROOT,
        help="Root directory containing per-UUID model folders.",
    )

    parser.add_argument(
        "--subject",
        default="m.*",
        help="NATS subject pattern to subscribe to. Default: m.*",
    )

    args = parser.parse_args()

    MODEL_TYPE = args.model_type
    MODEL_ROOT = args.models_root

    print("[Config] MODEL_TYPE          =", MODEL_TYPE)
    print("[Config] MODEL_ROOT          =", MODEL_ROOT)
    print("[Config] NATS_URL            =", args.nats_url)
    print("[Config] SUBJECT             =", args.subject)
    print("[Config] DEVICE              =", device)
    print("[Config] LOW_MOVEMENT_SCORE  =", LOW_MOVEMENT_SCORE)
    print("[Config] BATCH_WORKERS       =", BATCH_WORKERS)

    if MODEL_TYPE == "pth":
        # Initialize scaler once at startup.
        initialize_pth_infrastructure()

    try:
        asyncio.run(run(args.nats_url, args.subject))
    finally:
        # Clean shutdown of the batch executor.
        print("[Shutdown] Shutting down BATCH_EXECUTOR...")
        BATCH_EXECUTOR.shutdown(wait=True)
        print("[Shutdown] Done.")


if __name__ == "__main__":
    main()

    # Example runs:
    #
    # export DEVICE=cpu
    # export SCALER_PATH=scaler/inertial_scaler.pkl
    # export BATCH_WORKERS=4
    #
    # python multi_pred_nats_models.py --model-type pth
    #
    # python multi_pred_nats_models.py --model-type tflite