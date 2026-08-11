# Capture Deck

## Pieces

```
pc_client.py            Windows-only. Captures system audio (WASAPI loopback)
                         + a global hotkey. Runs NATIVELY on your PC - not
                         containerized (needs real audio hardware access).

backend_relay.py         Sits between pc_client.py and transcription_service.py.
(NEW)                    Opens one streaming ASR session per "segment" (the
                          audio between hotkey presses), and fans live audio +
                          transcript events out to any number of browser tabs.

transcription_service.py The GPU Qwen3-ASR model, wrapped in a WebSocket.
                          Unchanged from what you uploaded - just containerized.

index.html                Live monitor page. Shows a scrolling live-audio
(RECREATED)                scope plus a transcript line per segment that
                            fills in live (partial, italic) and locks in
                            (final, solid) as each segment finishes. Served
                            by backend_relay.py at "/".

local_test_server_1.py    Unchanged, separate tool - segments audio to WAV
                           files with no ASR involved, for testing capture +
                           hotkey without a GPU. Not part of docker-compose.
```

## Data flow

```
pc_client.py --/ws/capture--> backend_relay.py --/ws/transcribe--> transcription_service.py
                                     |
                                     +--/ws/monitor--> index.html (any number of tabs)
```

Each hotkey press in `pc_client.py` closes out the relay's current ASR
session (forcing a clean final transcript for that segment) and opens a
fresh one for the next segment - so `index.html` shows one growing line of
text per segment instead of one run-on transcript for the whole recording.

## Run it

```bash
docker compose up --build
```

This builds and starts:
- `transcriber` - the GPU ASR service on :8000 (needs an NVIDIA GPU + the
  NVIDIA Container Toolkit on the host; first boot downloads model weights,
  so give it a few minutes - the relay waits for its healthcheck before
  starting)
- `relay` - the bridge + web UI on :8001

`pc_client.py` is **not** part of the compose file - it needs to run
natively on the Windows PC whose audio you're capturing. Point it at
wherever the compose stack is reachable:

```bash
python pc_client.py --ws-url ws://<docker-host>:8001/ws/capture
```

Then open `http://<docker-host>:8001/` in a browser to watch the transcript
build live.

## Testing without a GPU

`backend_relay.py` degrades gracefully if `transcriber` isn't reachable - it
broadcasts an `error` event for that segment instead of crashing, so you can
still exercise capture + hotkey + the UI end to end against a stub ASR
service if you don't have a GPU handy locally.
