# SmartFall NATS Edge-Server Communication

This folder contains the edge-server communication part of the SmartFall framework. It includes the Wear OS smartwatch app, and the NATS-based cloud inference server.

The goal of this module is to support near-real-time fall detection by sending smartwatch sensor windows to a cloud server and receiving personalized fall-detection probabilities.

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
