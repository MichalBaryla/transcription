"""
Qwen3-ASR-1.7B streaming transcription service.

Wraps the official qwen_asr streaming API (vLLM backend) in a WebSocket
server so a backend/relay can stream raw audio in and get partial/final
transcripts out in real time.

Install:
    pip install fastapi "uvicorn[standard]" "qwen-asr[vllm]" numpy

Run:
    uvicorn transcription_service:app --host 0.0.0.0 --port 8000

Protocol (per WebSocket connection = one transcription session):
    Client -> Server:
        - binary frames: raw float32 PCM, 16 kHz, mono, little-endian
        - text frame: {"type": "finish"}   -> flush + finalize + close

    Server -> Client (text/JSON):
        - {"type": "partial", "text": "...", "language": "en"}
        - {"type": "final",   "text": "...", "language": "en"}
        - {"type": "error",   "message": "..."}
"""

import asyncio
import json
import logging

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from qwen_asr import Qwen3ASRModel

MODEL_PATH = "Qwen/Qwen3-ASR-1.7B"
GPU_MEMORY_UTILIZATION = 0.8
CHUNK_SIZE_SEC = 1.0          # matches Qwen team's documented streaming window
UNFIXED_CHUNK_NUM = 4         # keep last 4 chunks unfixed (per their eval config)
UNFIXED_TOKEN_NUM = 5         # token fallback window
SAMPLE_RATE = 16000

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("qwen-asr-ws")

app = FastAPI()
asr: Qwen3ASRModel = None  # set on startup


@app.on_event("startup")
def load_model():
    global asr
    log.info("Loading %s onto GPU ...", MODEL_PATH)
    asr = Qwen3ASRModel.LLM(
        model=MODEL_PATH,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_new_tokens=32,
    )
    log.info("Model loaded, ready for streaming sessions.")


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model": MODEL_PATH}


@app.websocket("/ws/transcribe")
async def transcribe_ws(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_event_loop()

    state = asr.init_streaming_state(
        unfixed_chunk_num=UNFIXED_CHUNK_NUM,
        unfixed_token_num=UNFIXED_TOKEN_NUM,
        chunk_size_sec=CHUNK_SIZE_SEC,
    )
    chunk_samples = int(SAMPLE_RATE * CHUNK_SIZE_SEC)
    buf = np.zeros(0, dtype=np.float32)

    async def send_state(kind: str):
        await ws.send_text(json.dumps({
            "type": kind,
            "text": getattr(state, "text", "") or "",
            "language": getattr(state, "language", "") or "",
        }))

    try:
        while True:
            message = await ws.receive()

            if message.get("bytes") is not None:
                raw = message["bytes"]
                if len(raw) % 4 != 0:
                    log.warning("Dropping malformed audio frame (%d bytes)", len(raw))
                    continue

                buf = np.concatenate([buf, np.frombuffer(raw, dtype=np.float32)])

                while len(buf) >= chunk_samples:
                    piece, buf = buf[:chunk_samples], buf[chunk_samples:]
                    await loop.run_in_executor(None, asr.streaming_transcribe, piece, state)
                    await send_state("partial")

            elif message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                if payload.get("type") == "finish":
                    if len(buf) > 0:
                        await loop.run_in_executor(None, asr.streaming_transcribe, buf, state)
                        buf = np.zeros(0, dtype=np.float32)
                    await loop.run_in_executor(None, asr.finish_streaming_transcribe, state)
                    await send_state("final")
                    break

    except WebSocketDisconnect:
        log.info("Client disconnected, finalizing session state.")
        try:
            await loop.run_in_executor(None, asr.finish_streaming_transcribe, state)
        except Exception:
            pass

    except Exception as e:
        log.exception("Transcription session error")
        try:
            await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        except Exception:
            pass
