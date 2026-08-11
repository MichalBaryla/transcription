"""
Local test server for audio segmentation by hotkey.

Listens for the same audio stream pc_client.py already sends (float32
16kHz mono PCM over a WebSocket), accumulates it in memory, and every
time it receives a {"type": "highlight"} control message (sent by
pc_client's hotkey handler) it writes everything accumulated so far
out as one WAV file, then starts accumulating the next segment. On
disconnect, whatever's left in the current segment is flushed too.

This is a standalone local test server - it doesn't do transcription,
it's purely for verifying the capture -> hotkey -> segmentation flow
end to end before wiring up the real GPU transcription service.

It also serves a live browser monitor (index.html): any number of
browser tabs can connect to /ws/monitor to watch a capture session as
it happens - live audio + a "reel" for each segment that appears as
soon as the hotkey fires and flips from "pending" to "saved" once the
WAV is written. The monitor is purely observational; it never talks to
pc_client.py directly, only to this server.

Install:
    pip install fastapi "uvicorn[standard]" numpy soundfile

Run:
    uvicorn local_test_server_1:app --host 0.0.0.0 --port 8001

Point pc_client.py at it (normal online mode, no --offline needed):
    python pc_client.py --ws-url ws://localhost:8001/ws/capture

Watch it live in a browser (this server serves index.html itself, so
this just works - no separate static server needed):
    http://localhost:8001/

Segments are written to ./recordings/<session-id>/segment_XXX_<time>.wav
"""

from __future__ import annotations

import datetime
import json
import logging
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

SAMPLE_RATE = 16000
CHANNELS = 1
BYTES_PER_SAMPLE = 4  # float32
OUTPUT_DIR = Path("recordings")
INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("local-test-server")

app = FastAPI()

# ---- live monitor (index.html) support -----------------------------------
# Any number of browser tabs can open index.html / GET "/" and connect to
# /ws/monitor to watch a capture session live. They get the raw audio
# bytes (same PCM pc_client.py streams in) plus the same session/highlight/
# finish/segment_saved events index.html's JS already expects.
monitor_clients: set[WebSocket] = set()


async def broadcast_to_monitors(message: str | bytes) -> None:
    """Fan a message out to every connected monitor, dropping dead sockets."""
    if not monitor_clients:
        return
    dead = []
    for client in monitor_clients:
        try:
            if isinstance(message, (bytes, bytearray)):
                await client.send_bytes(message)
            else:
                await client.send_text(message)
        except Exception:
            dead.append(client)
    for client in dead:
        monitor_clients.discard(client)


def segment_duration_sec(buffer: bytearray) -> float:
    return (len(buffer) // BYTES_PER_SAMPLE) / SAMPLE_RATE


def save_segment(session_dir: Path, segment_index: int, buffer: bytearray) -> Path | None:
    if len(buffer) == 0:
        log.info("Segment %03d is empty, skipping save", segment_index)
        return None

    samples = np.frombuffer(bytes(buffer), dtype=np.float32).reshape(-1, CHANNELS)
    timestamp = datetime.datetime.now().strftime("%H%M%S")
    path = session_dir / f"segment_{segment_index:03d}_{timestamp}.wav"

    sf.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
    duration_sec = len(samples) / SAMPLE_RATE
    log.info("Saved %s (%.2fs)", path, duration_sec)
    return path


async def flush_and_notify(
    ws: WebSocket,
    session_dir: Path,
    segment_index: int,
    buffer: bytearray,
    notify_client: bool,
) -> Path | None:
    """Write out `buffer` as segment `segment_index`, ack the capture client
    (pc_client.py) if it's still connected, and tell any monitors watching
    so their pending reel flips to "saved"."""
    duration = segment_duration_sec(buffer)
    saved_path = save_segment(session_dir, segment_index, buffer)

    if notify_client:
        try:
            await ws.send_text(json.dumps({
                "type": "segment_saved",
                "segment": segment_index,
                "path": str(saved_path) if saved_path else None,
            }))
        except Exception:
            pass

    await broadcast_to_monitors(json.dumps({
        "type": "segment_saved",
        "segment": segment_index,
        "path": str(saved_path) if saved_path else None,
        "duration_sec": duration,
    }))
    return saved_path


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/")
def index():
    """Serve the live monitor page so you can just open http://host:8001/."""
    if INDEX_HTML_PATH.exists():
        return FileResponse(INDEX_HTML_PATH)
    return {"status": "ok", "note": "index.html not found next to this script"}


@app.websocket("/ws/monitor")
async def monitor_ws(ws: WebSocket):
    """index.html connects here. Receive-only from the server's point of
    view - we just keep the socket open and stream events/audio at it until
    it disconnects."""
    await ws.accept()
    monitor_clients.add(ws)
    log.info("Monitor connected (%d watching)", len(monitor_clients))
    try:
        while True:
            # index.html never sends anything back; block here until it
            # disconnects, ignoring anything it does send.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        monitor_clients.discard(ws)
        log.info("Monitor disconnected (%d watching)", len(monitor_clients))


@app.websocket("/ws/capture")
async def capture_ws(ws: WebSocket):
    await ws.accept()

    session_id = uuid.uuid4().hex[:8]
    session_dir = OUTPUT_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    log.info("New session %s -> %s", session_id, session_dir)

    await broadcast_to_monitors(json.dumps({
        "type": "session_start",
        "session_id": session_id,
    }))

    buffer = bytearray()
    segment_index = 1

    try:
        while True:
            message = await ws.receive()

            if message.get("bytes") is not None:
                chunk = message["bytes"]
                buffer.extend(chunk)
                # mirror the raw PCM straight to any monitors so they can
                # draw the live scope and accumulate their own segment view
                await broadcast_to_monitors(chunk)

            elif message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if payload.get("type") == "highlight":
                    # tell monitors to snapshot *before* we clear the
                    # buffer, so their reel index lines up with ours
                    await broadcast_to_monitors(json.dumps({"type": "highlight"}))
                    await flush_and_notify(ws, session_dir, segment_index, buffer, notify_client=True)
                    buffer = bytearray()
                    segment_index += 1

                elif payload.get("type") == "finish":
                    await broadcast_to_monitors(json.dumps({"type": "finish"}))
                    await flush_and_notify(ws, session_dir, segment_index, buffer, notify_client=False)
                    buffer = bytearray()
                    break

    except WebSocketDisconnect:
        log.info("Session %s disconnected, flushing final segment", session_id)
        await broadcast_to_monitors(json.dumps({"type": "finish"}))
        await flush_and_notify(ws, session_dir, segment_index, buffer, notify_client=False)

    except Exception:
        log.exception("Session %s error", session_id)
        try:
            await broadcast_to_monitors(json.dumps({"type": "finish"}))
            await flush_and_notify(ws, session_dir, segment_index, buffer, notify_client=False)
        except Exception:
            pass

    finally:
        await broadcast_to_monitors(json.dumps({"type": "session_end"}))
