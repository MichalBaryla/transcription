"""
PC audio capture + global hotkey client.

Captures SYSTEM audio (everything playing on the PC - not the
microphone) via WASAPI loopback, streams it to the transcription
WebSocket (transcription_service.py, or later the backend relay) as
float32 16kHz mono PCM, and listens for a global hotkey that sends a
"highlight" control event over the same connection so the frontend can
change the transcript's color at that moment.

WASAPI loopback is Windows-only, using PyAudioWPatch - a patched PyAudio
built specifically to expose loopback devices (plain sounddevice/
PortAudio does not support this). Each output device (speakers/
headphones) has a corresponding loopback device you open like a normal
input. The device's native sample rate/channel count (usually 48000Hz
stereo) is captured as-is and then downmixed + resampled to 16kHz mono
before it goes anywhere else - the rest of the pipeline (WS protocol,
transcription service, local test server) is unaffected.

Install (Windows only):
    pip install pyaudiowpatch numpy scipy soundfile websockets pynput

List loopback devices (pick an index for --device if you have more than
one output device, e.g. speakers vs. a headset):
    python pc_client.py --list-devices

Run (system audio -> local transcription service):
    python pc_client.py --ws-url ws://localhost:8000/ws/transcribe

Change the hotkey (pynput format):
    python pc_client.py --hotkey "<ctrl>+<alt>+h"

Save captured audio locally for testing (works even if the WS server is
down/unreachable - recording is independent of the network connection):
    python pc_client.py --save-audio capture.wav

Test the hotkey-triggered segmentation flow against a local server that
accumulates audio and saves a WAV file each time the hotkey fires (see
local_test_server.py) - normal online mode, just point at it:
    python pc_client.py --ws-url ws://localhost:8001/ws/capture

Test capture + hotkey with NO server at all (skips connecting entirely -
just captures audio, listens for the hotkey, and optionally records to
disk). To restore normal server communication, just drop the flag:
    python pc_client.py --offline --save-audio capture.wav
"""

import argparse
import asyncio
import json
import queue
import signal
import sys
import threading
from fractions import Fraction

import numpy as np
import pyaudiowpatch as pyaudio
import soundfile as sf
import websockets
from pynput import keyboard
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_MS = 250  # audio chunk size sent per WS frame
PA_FORMAT = pyaudio.paFloat32
DEFAULT_WS_URL = "ws://localhost:8000/ws/transcribe"
DEFAULT_HOTKEY = "<ctrl>+<alt>+h"


def list_loopback_devices():
    p = pyaudio.PyAudio()
    try:
        print("Available WASAPI loopback devices (use --device <index>):")
        found = False
        for dev in p.get_loopback_device_info_generator():
            found = True
            print(f"  [{dev['index']}] {dev['name']} "
                  f"(default {int(dev['defaultSampleRate'])}Hz, {dev['maxInputChannels']}ch)")
        if not found:
            print("  (none found - is WASAPI available on this system?)")
    finally:
        p.terminate()


class PCTranscriptClient:
    def __init__(self, ws_url: str, hotkey: str, device, save_audio_path: str = None,
                 offline: bool = False):
        self.ws_url = ws_url
        self.hotkey = hotkey
        self.device = device
        self.offline = offline
        self.loop = None
        self.ws = None
        self.audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self._stop = threading.Event()
        self.stream = None
        self.hotkey_listener = None

        # local recording, for offline/local testing - independent of the
        # websocket connection so it works even without a server running
        self.save_audio_path = save_audio_path
        self.record_queue = queue.Queue() if save_audio_path else None
        self.audio_file = None
        self.recorder_thread = None

        # set once the loopback device is resolved in start_audio_stream()
        self.native_samplerate = None
        self.native_channels = None
        self._pa = None

    # ---- audio capture (WASAPI loopback via PyAudioWPatch: system audio, not mic) ----
    def _process_block(self, raw_bytes: bytes):
        arr = np.frombuffer(raw_bytes, dtype=np.float32)
        if self.native_channels > 1:
            arr = arr.reshape(-1, self.native_channels)
            mono = arr.mean(axis=1)
        else:
            mono = arr

        if self.native_samplerate != SAMPLE_RATE:
            frac = Fraction(SAMPLE_RATE, self.native_samplerate).limit_denominator(1000)
            mono = resample_poly(mono, frac.numerator, frac.denominator)

        data = mono.astype(np.float32).reshape(-1, CHANNELS)
        self.audio_queue.put(data.tobytes())
        if self.record_queue is not None:
            self.record_queue.put(data)

    def _pyaudio_callback(self, in_data, frame_count, time_info, status):
        if status:
            print(f"[audio] status flag: {status}", file=sys.stderr)
        self._process_block(in_data)
        return (None, pyaudio.paContinue)

    def _resolve_loopback_device(self):
        if self.device is not None:
            info = self._pa.get_device_info_by_index(self.device)
            if not info.get("isLoopbackDevice", False):
                raise RuntimeError(
                    f"Device {self.device} ('{info.get('name')}') is not a WASAPI "
                    "loopback device. Run --list-devices and pick one of the "
                    "listed loopback devices."
                )
            return info
        try:
            return self._pa.get_default_wasapi_loopback()
        except OSError as e:
            raise RuntimeError(
                "No default WASAPI loopback device found. Run --list-devices "
                "and pass one explicitly with --device, or confirm WASAPI is "
                f"available on this system. Original error: {e}"
            ) from e

    def start_audio_stream(self):
        self._pa = pyaudio.PyAudio()
        device_info = self._resolve_loopback_device()

        self.native_samplerate = int(device_info["defaultSampleRate"])
        self.native_channels = int(device_info["maxInputChannels"])
        blocksize = int(self.native_samplerate * BLOCK_MS / 1000)

        try:
            self.stream = self._pa.open(
                format=PA_FORMAT,
                channels=self.native_channels,
                rate=self.native_samplerate,
                frames_per_buffer=blocksize,
                input=True,
                input_device_index=device_info["index"],
                stream_callback=self._pyaudio_callback,
            )
        except Exception as e:
            self._pa.terminate()
            raise RuntimeError(
                "Failed to open WASAPI loopback stream. Confirm pyaudiowpatch "
                f"is installed and this is running on Windows. Original error: {e}"
            ) from e

        self.stream.start_stream()
        print(
            f"[audio] system-audio loopback: '{device_info['name']}' "
            f"({self.native_samplerate}Hz/{self.native_channels}ch) "
            f"-> resampled to {SAMPLE_RATE}Hz mono, {BLOCK_MS}ms chunks"
        )

    def stop_audio_stream(self):
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
        if self._pa is not None:
            self._pa.terminate()

    # ---- local recording (testing only) ----
    def start_recording(self):
        if not self.save_audio_path:
            return
        self.audio_file = sf.SoundFile(
            self.save_audio_path,
            mode="w",
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            subtype="FLOAT",
        )
        self.recorder_thread = threading.Thread(target=self._recorder_loop, daemon=True)
        self.recorder_thread.start()
        print(f"[record] saving captured audio to {self.save_audio_path}")

    def _recorder_loop(self):
        # keeps draining the queue after stop is signalled so nothing
        # captured right before shutdown gets dropped
        while not self._stop.is_set() or not self.record_queue.empty():
            try:
                data = self.record_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if self.audio_file is not None:
                self.audio_file.write(data)

    def stop_recording(self):
        if not self.save_audio_path:
            return
        if self.recorder_thread is not None:
            self.recorder_thread.join(timeout=2)
        if self.audio_file is not None:
            self.audio_file.close()
            print(f"[record] saved audio to {self.save_audio_path}")

    # ---- hotkey ----
    def start_hotkey_listener(self):
        def on_activate():
            if self.offline:
                print(f"\n[hotkey] {self.hotkey} pressed -> highlight (offline, not sent)")
                return
            print(f"\n[hotkey] {self.hotkey} pressed -> sending highlight")
            if self.loop and self.ws is not None:
                asyncio.run_coroutine_threadsafe(self._send_highlight(), self.loop)

        self.hotkey_listener = keyboard.GlobalHotKeys({self.hotkey: on_activate})
        self.hotkey_listener.start()
        print(f"[hotkey] listening for {self.hotkey}")

    def stop_hotkey_listener(self):
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()

    async def _send_highlight(self):
        try:
            await self.ws.send(json.dumps({"type": "highlight"}))
        except Exception as e:
            print(f"[ws] failed to send highlight: {e}", file=sys.stderr)

    # ---- websocket send/receive loops ----
    async def _sender(self):
        while not self._stop.is_set():
            try:
                chunk = await asyncio.get_running_loop().run_in_executor(None, self.audio_queue.get, True, 0.5)
            except queue.Empty:
                continue
            try:
                await self.ws.send(chunk)
            except websockets.ConnectionClosed:
                break

    async def _receiver(self):
        try:
            async for message in self.ws:
                if isinstance(message, (bytes, bytearray)):
                    continue
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                kind = payload.get("type")
                text = payload.get("text", "")
                if kind in ("partial", "final"):
                    print(f"\r[{kind}] {text}", end="", flush=True)
                    if kind == "final":
                        print()
                elif kind == "error":
                    print(f"\n[server error] {payload.get('message')}", file=sys.stderr)
        except websockets.ConnectionClosed:
            pass

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.start_audio_stream()
        self.start_hotkey_listener()
        self.start_recording()

        try:
            if self.offline:
                await self._run_offline()
            else:
                await self._run_online()
        finally:
            self.stop_audio_stream()
            self.stop_hotkey_listener()
            self.stop_recording()

    async def _run_offline(self):
        # No server communication at all - just capture/hotkey/recording.
        # Drop --offline to restore normal websocket streaming.
        print("[offline] server communication disabled - capturing locally only")
        while not self._stop.is_set():
            # nothing consumes audio_queue in offline mode (no _sender running)
            # so drain it here to avoid unbounded memory growth
            while not self.audio_queue.empty():
                self.audio_queue.get_nowait()
            await asyncio.sleep(0.2)

    async def _run_online(self):
        backoff = 1
        while not self._stop.is_set():
            try:
                print(f"[ws] connecting to {self.ws_url} ...")
                async with websockets.connect(self.ws_url, max_size=None) as ws:
                    self.ws = ws
                    backoff = 1
                    print("[ws] connected")
                    while not self.audio_queue.empty():
                        self.audio_queue.get_nowait()
                    await asyncio.gather(self._sender(), self._receiver())
            except (websockets.ConnectionClosed, OSError) as e:
                print(f"[ws] disconnected: {e}, retrying in {backoff}s", file=sys.stderr)
            finally:
                self.ws = None
            if self._stop.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15)

    def stop(self):
        self._stop.set()


def parse_args():
    p = argparse.ArgumentParser(description="PC audio capture + hotkey client")
    p.add_argument("--ws-url", default=DEFAULT_WS_URL,
                    help="WebSocket URL of the transcription service or backend relay")
    p.add_argument("--hotkey", default=DEFAULT_HOTKEY,
                    help="Global hotkey combo, pynput format, e.g. '<ctrl>+<alt>+h'")
    p.add_argument("--device", type=int, default=None,
                    help="WASAPI loopback device index to capture from (run "
                         "--list-devices to see options; defaults to the "
                         "default output device's loopback)")
    p.add_argument("--list-devices", action="store_true",
                    help="List WASAPI loopback devices and exit")
    p.add_argument("--save-audio", default=None, metavar="PATH",
                    help="Save captured audio locally to this WAV path, for offline "
                         "testing (recording works even without a server connection)")
    p.add_argument("--offline", action="store_true",
                    help="Disable server communication entirely - capture/hotkey/"
                         "recording only, no websocket connection. Drop this flag "
                         "to restore normal server streaming.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        list_loopback_devices()
        return

    client = PCTranscriptClient(
        ws_url=args.ws_url,
        hotkey=args.hotkey,
        device=args.device,
        save_audio_path=args.save_audio,
        offline=args.offline,
    )

    def handle_sigint(*_):
        print("\n[main] shutting down...")
        client.stop()

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
