# SmartFall NATS Edge-Server Communication

This folder contains the edge-server communication part of the SmartFall framework. It includes the Android phone app, the Wear OS smartwatch app, and the NATS-based cloud inference server.

The goal of this module is to support near-real-time fall detection by sending smartwatch sensor windows to a cloud server and receiving personalized fall-detection probabilities.

---

## System Overview

SmartFall uses an edge-cloud design.

```text
Phone App
   |
   | sends user/device UUID to watch
   v
Wear OS App
   |
   | collects accelerometer data
   | builds sensor windows
   | sends NATS request
   v
NATS Inference Server
   |
   | loads personalized model for UUID
   | runs inference
   | returns fall probability
   v
Wear OS App
   |
   | aggregates recent probabilities
   | decides fall / no-fall
```

The watch is responsible for collecting sensor data and making the final edge-side decision. The server is responsible for running personalized model inference.

---

## Repository Structure

```text
SmartFall_NATS/
├── multi_pred_nats_models.py
├── update_personalized_models.py
├── ttf_student_model.py
├── requirements.txt
├── scaler/
│   └── inertial_scaler.pkl
└── SmartFallApplication_With_NATS-main/
    ├── app/
    └── wear/
```

The `app/` module is the Android phone application.

The `wear/` module is the Wear OS smartwatch application.

The Python files in the root of `SmartFall_NATS/` are used on the server side.

---

## Main Communication Flow

The watch communicates with the server using NATS request-reply messaging.

The NATS subject format is:

```text
m.<uuid>
```

Example:

```text
m.3d11b75c-7d46-4b35-8b13-30d7dbbb31eb
```

The UUID identifies the user/device. The server extracts the UUID from the subject and loads the corresponding personalized model.

The server returns one float value, which represents the fall probability.

Example response:

```text
0.87
```

---

## Payload Format

The watch sends compact binary payloads to reduce communication overhead.

The binary format is named:

```text
SFN1
```

Two payload modes are supported.

### Single-window mode

Used when the watch sends one sensor window per request.

```text
SFN1 version 1
shape: [128][3]
```

This means one accelerometer window with 128 samples and 3 axes.

---

### Batch-window mode

Used when the watch sends multiple windows in one request.

```text
SFN1 version 2
shape: [W][128][3]
```

The server runs inference for the windows and returns one averaged probability.

This reduces the number of NATS requests and allows the server to process multiple windows together.

---

## Starting the Phone and Wear Apps

Open the Android project in Android Studio:

```text
SmartFall_NATS/SmartFallApplication_With_NATS-main/
```

Let Gradle sync completely before running the apps.

---

## Step 1: Start the Phone App

In Android Studio:

1. Select the `app` module.
2. Select a paired Android phone or emulator. (Requires Gradle JDK: Oracle OpenJDK 18.0.2)
3. Click **Run**.

The phone app is used to manage user-side setup and send the UUID to the watch.

The phone-side module is located at:

```text
SmartFallApplication_With_NATS-main/app/
```

The phone app sends messages to the watch using the Wear OS data/message layer.

---

## Step 2: Start the Wear App

In Android Studio:

1. Select the `wear` module.
2. Select the Wear OS watch or emulator.
3. Click **Run**.
4. Open the app on the watch.
5. Confirm that the watch receives the UUID.
6. Start or activate monitoring.

The watch-side module is located at:

```text
SmartFallApplication_With_NATS-main/wear/
```

Once monitoring is active, the watch starts collecting sensor samples and sends inference requests to the NATS server.

---

## Step 3: Start the NATS Inference Server

The main server script is:

```text
multi_pred_nats_models.py
```

This script subscribes to:

```text
m.*
```

For every request, it:

1. Extracts the UUID from the NATS subject.
2. Loads the corresponding personalized model.
3. Parses the sensor payload.
4. Runs model inference.
5. Sends one probability value back to the watch.

---

## Python Environment Setup

Create a Python virtual environment:

```bash
cd SmartFall_NATS
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Server with PyTorch Models

Use this mode when the server should run personalized `_kd.pth` models.

```bash
export NATS_URL="nats://<username>@<server-address>:4224"
export MODEL_ROOT="/path/to/personalized_models"
export SCALER_PATH="scaler/inertial_scaler.pkl"
export DEVICE="cpu"
export BATCH_WORKERS=4

python multi_pred_nats_models.py \
  --model-type pth \
  --nats-url "$NATS_URL" \
  --models-root "$MODEL_ROOT" \
  --subject "m.*"
```

Expected model cache structure:

```text
personalized_models/
├── default/
│   └── default_kd.pth
├── <uuid-1>/
│   └── <uuid-1>_kd.pth
└── <uuid-2>/
    └── <uuid-2>_kd.pth
```

For batch requests, the PyTorch server can process multiple windows in parallel using `BATCH_WORKERS`.

---

## Running the Server with TFLite Models

Use this mode when the server should run personalized `.tflite` models.

```bash
export NATS_URL="nats://<username>@<server-address>:4224"
export MODEL_ROOT="/path/to/personalized_models"

python multi_pred_nats_models.py \
  --model-type tflite \
  --nats-url "$NATS_URL" \
  --models-root "$MODEL_ROOT" \
  --subject "m.*"
```

Expected model cache structure:

```text
personalized_models/
├── default/
│   └── default.tflite
├── <uuid-1>/
│   └── <uuid-1>.tflite
└── <uuid-2>/
    └── <uuid-2>.tflite
```

---

## Updating Cached Personalized Models

The script below updates the local server model cache with the latest personalized models:

```text
update_personalized_models.py
```

This script is used after new personalized models are trained and stored in the backend.

It performs the following tasks:

```text
1. Connects to the backend database.
2. Finds users with available personalized models.
3. Reads the latest or best model for each user.
4. Downloads/reconstructs the model file.
5. Saves the model into the server-side model cache.
6. Allows the inference server to load the updated model for future requests.
```

Run it with environment variables:

```bash
export CB_CONN_STR="couchbase://<server-address>"
export CB_USER="<username>"
export CB_PASS="<password>"
export MODELS_ROOT="/path/to/personalized_models"

python update_personalized_models.py
```

---

## Important Watch-Side Files

The most important Wear OS files are:

### `MainActivity.java`

Starts the watch app, handles user actions, receives UUID information from the phone, and starts monitoring.

---

### `SensorService.java`

Collects accelerometer samples from the watch sensors and forwards them to the prediction pipeline.

---

### `Prediction.java`

Maintains the sliding window logic.

It manages:

```text
beta queue  -> one 128-sample sensor window
alpha queue -> group of recent beta windows
decision logic -> fall / no-fall
```

It decides whether to use single-window NATS inference or batch-window NATS inference based on the configuration.

---

### `PersonalizedPredictionLSTM.java`

Sends inference requests from the watch to the NATS server.

It handles:

```text
NATS request-reply
single-window requests
batch-window requests
request timeout
low-movement bypass
server response parsing
```

---

### `InferenceBinary.java`

Encodes sensor windows into the compact `SFN1` binary format.

It supports:

```text
SFN1 v1 -> one 128x3 window
SFN1 v2 -> batch of W 128x3 windows
```

---

### `NatsManager.java`

Creates and manages the NATS connection from the watch.

It handles connection setup, reconnect behavior, and access to the active NATS connection.

---

### `SmartFallConfig.java`

Stores watch-side configuration values.

Important values include:

```text
BETA_LIMIT
ALPHA_LIMIT
STEP_SIZE
USE_BATCH_NATS
NATS_BATCH_WINDOW_COUNT
LOW_MOVEMENT_SCORE
```

Use this file to switch between single-window and batch-window NATS inference.

---

### `ModelConfig.java`

Stores user and model information on the watch, including the UUID, model version, and threshold values.

---

## Important Server-Side Files

### `multi_pred_nats_models.py`

Main NATS inference server.

It supports:

```text
.tflite models
_kd.pth models
single-window payloads
batch-window payloads
per-UUID model loading
default model fallback
```

For `_kd.pth` models, it uses:

```text
ttf_student_model.py
scaler/inertial_scaler.pkl
```

---

### `ttf_student_model.py`

Defines the PyTorch model architecture used for `_kd.pth` inference.

---

### `update_personalized_models.py`

Updates the cached personalized models on the server with the latest trained models from the backend.

This script is useful when new models are trained by the Automated Training Service and need to be made available to the NATS inference server.

---

## End-to-End Execution Order

Use this order for a complete demo or experiment:

```text
1. Start the NATS server.
2. Start multi_pred_nats_models.py on the server.
3. Start the Android phone app.
4. Start the Wear OS app.
5. Send/confirm the UUID from phone to watch.
6. Activate monitoring on the watch.
7. Watch collects sensor data and sends NATS requests.
8. Server runs personalized inference and returns probabilities.
9. Watch aggregates probabilities and makes fall/no-fall decisions.
10. If models are retrained later, run update_personalized_models.py to refresh the server cache.
```

---

## Single vs Batch NATS Mode

The watch can send one window at a time or multiple windows together.

### Single-window mode

```text
USE_BATCH_NATS = false
```

Flow:

```text
one 128x3 window
   -> one NATS request
   -> one server probability
   -> watch averages recent probabilities
```

---

### Batch-window mode

```text
USE_BATCH_NATS = true
```

Flow:

```text
W windows
   -> one NATS request
   -> server processes batch
   -> server returns one averaged probability
```

Batch mode reduces request overhead and is useful when the watch is producing many overlapping windows.

---

## Summary

The SmartFall NATS module connects the smartwatch edge device to the cloud inference server. The watch collects accelerometer windows and sends them to the server over NATS. The server loads the personalized model for the UUID, runs inference, and returns a fall probability. The watch then aggregates probabilities and makes the final fall/no-fall decision.

The main server entry point is:

```bash
python multi_pred_nats_models.py --model-type pth
```

The script used to refresh cached personalized models is:

```bash
python update_personalized_models.py
```