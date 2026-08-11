"""
Backend relay: sits between pc_client.py (system-audio capture) and
transcription_service.py (Qwen3-ASR), and fans the live transcript out to
any number of browser tabs watching index.html.

                        binary PCM + {"highlight"/"finish"}
    pc_client.py  ------------------------------------------->   THIS
                  <------------------------------------------    RELAY
                        {"partial"/"final"/"error"}                |
                                                                     | ws client,
                                                                     | one session
                                                                     | per segment
                                                                     v
                                                          transcription_service.py
                                                              (/ws/transcribe)

    index.html (N tabs)  <---- /ws/monitor ----  THIS RELAY
        gets: raw audio bytes (for the live scope) + session_start /
        segment_start / partial / final / error / session_end events

Each "segment" - the audio between session start and the first hotkey
press, or between two hotkey presses, or between the last hotkey press
and session end - gets its OWN streaming session against
transcription_service.py. transcription_service.py's protocol only
supports a single "finish" per connection (it finalizes and closes), so
that's the natural unit for one clean partial-...-final transcript; the
relay just opens a fresh connection for the next segment right after.

Install:
    pip install fastapi "uvicorn[standard]" websockets

Run:
    uvicorn backend_relay:app --host 0.0.0.0 --port 8001

Env:
    TRANSCRIBE_WS_URL   ws URL of transcription_service.py's /ws/transcribe
                         (default: ws://localhost:8000/ws/transcribe;
                         in docker-compose this is ws://transcriber:8000/ws/transcribe)

pc_client.py points at this relay exactly like it pointed at the old
local test server - nothing changes on that side:
    python pc_client.py --ws-url ws://localhost:8001/ws/capture

Watch it live in a browser (this relay serves index.html itself):
    http://localhost:8001/
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path

import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

TRANSCRIBE_WS_URL = os.environ.get("TRANSCRIBE_WS_URL", "ws://localhost:8000/ws/transcribe")
INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("backend-relay")

app = FastAPI()

# ---- live monitor (index.html) fan-out ------------------------------------
monitor_clients: set[WebSocket] = set()


async def broadcast_to_monitors(message: str | bytes) -> None:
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


@app.get("/healthz")
def healthz():
    return {"status": "ok", "transcribe_url": TRANSCRIBE_WS_URL}


@app.get("/")
def index():
    if INDEX_HTML_PATH.exists():
        return FileResponse(INDEX_HTML_PATH)
    return {"status": "ok", "note": "index.html not found next to this script"}


@app.websocket("/ws/monitor")
async def monitor_ws(ws: WebSocket):
    await ws.accept()
    monitor_clients.add(ws)
    log.info("Monitor connected (%d watching)", len(monitor_clients))
    try:
        while True:
            # index.html never sends anything back; block until it disconnects
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        monitor_clients.discard(ws)
        log.info("Monitor disconnected (%d watching)", len(monitor_clients))


# ---- per-segment bridge to transcription_service.py ------------------------
class SegmentTranscriber:
    """Owns exactly one streaming session against transcription_service.py
    for a single segment. Sending audio in and reading partial/final
    transcripts back out run as two small background tasks so a slow ASR
    reply never blocks accepting the next audio chunk from pc_client.py."""

    def __init__(self, segment_index: int, on_message):
        self.segment_index = segment_index
        self.on_message = on_message  # async callback(dict)
        self.final_text = ""
        self._audio_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._asr_ws = None
        self._sender_task: asyncio.Task | None = None
        self._reader_task: asyncio.Task | None = None

    async def start(self) -> None:
        self._asr_ws = await websockets.connect(TRANSCRIBE_WS_URL, max_size=None)
        self._sender_task = asyncio.create_task(self._sender())
        self._reader_task = asyncio.create_task(self._reader())

    async def send_audio(self, chunk: bytes) -> None:
        await self._audio_q.put(chunk)

    async def _sender(self):
        try:
            while True:
                chunk = await self._audio_q.get()
                if chunk is None:  # sentinel from finish(): wrap up this segment
                    await self._asr_ws.send(json.dumps({"type": "finish"}))
                    return
                await self._asr_ws.send(chunk)
        except Exception:
            log.exception("segment %d: sender failed", self.segment_index)

    async def _reader(self):
        try:
            async for message in self._asr_ws:
                if isinstance(message, (bytes, bytearray)):
                    continue
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                payload["segment"] = self.segment_index
                if payload.get("type") == "final":
                    self.final_text = payload.get("text", "")
                await self.on_message(payload)
        except websockets.ConnectionClosed:
            pass
        except Exception:
            log.exception("segment %d: reader failed", self.segment_index)

    async def finish(self) -> str:
        """Signal end-of-segment, wait for the final transcript, tear down."""
        await self._audio_q.put(None)
        if self._sender_task:
            await self._sender_task
        if self._reader_task:
            await self._reader_task
        try:
            await self._asr_ws.close()
        except Exception:
            pass
        return self.final_text


class NoopTranscriber:
    """Stand-in used when transcription_service.py can't be reached. Keeps
    capture/hotkey flowing without a transcript rather than killing the
    session outright."""

    def __init__(self, segment_index: int):
        self.segment_index = segment_index
        self.final_text = ""

    async def send_audio(self, chunk: bytes) -> None:
        pass

    async def finish(self) -> str:
        return ""


async def make_transcriber(segment_index: int, on_message) -> SegmentTranscriber | NoopTranscriber:
    transcriber = SegmentTranscriber(segment_index, on_message)
    try:
        await transcriber.start()
        return transcriber
    except Exception as e:
        log.error("segment %d: could not reach transcription service (%s)", segment_index, e)
        await on_message({
            "type": "error",
            "segment": segment_index,
            "message": f"transcription service unreachable: {e}",
        })
        return NoopTranscriber(segment_index)


@app.websocket("/ws/capture")
async def capture_ws(ws: WebSocket):
    await ws.accept()

    session_id = uuid.uuid4().hex[:8]
    log.info("New capture session %s", session_id)
    await broadcast_to_monitors(json.dumps({"type": "session_start", "session_id": session_id}))

    async def on_asr_message(payload: dict) -> None:
        # every partial/final/error goes straight out to whoever's watching...
        await broadcast_to_monitors(json.dumps(payload))
        # ...and back to the capture client itself - pc_client.py's own
        # _receiver() already expects exactly this "partial"/"final"/"error"
        # shape (it was written to talk to transcription_service.py
        # directly), so nothing there needs to change either.
        try:
            await ws.send_text(json.dumps(payload))
        except Exception:
            pass

    segment_index = 1
    # broadcast segment_start BEFORE connecting, so a connection failure's
    # "error" event always lands after the line already exists in the UI
    await broadcast_to_monitors(json.dumps({"type": "segment_start", "segment": segment_index}))
    transcriber = await make_transcriber(segment_index, on_asr_message)

    async def roll_segment():
        nonlocal transcriber, segment_index
        final_text = await transcriber.finish()
        log.info("Session %s segment %d final: %r", session_id, transcriber.segment_index, final_text)
        segment_index += 1
        await broadcast_to_monitors(json.dumps({"type": "segment_start", "segment": segment_index}))
        transcriber = await make_transcriber(segment_index, on_asr_message)

    try:
        while True:
            message = await ws.receive()

            if message.get("bytes") is not None:
                chunk = message["bytes"]
                await transcriber.send_audio(chunk)
                # mirror raw PCM to monitors too, for the live scope
                await broadcast_to_monitors(chunk)

            elif message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if payload.get("type") == "highlight":
                    await roll_segment()

                elif payload.get("type") == "finish":
                    await transcriber.finish()
                    break

    except WebSocketDisconnect:
        log.info("Session %s disconnected, finalizing last segment", session_id)
        await transcriber.finish()

    except Exception:
        log.exception("Session %s error", session_id)
        try:
            await transcriber.finish()
        except Exception:
            pass

    finally:
        await broadcast_to_monitors(json.dumps({"type": "session_end"}))
