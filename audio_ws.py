import asyncio
import http.server
import json
import os
import queue
import socketserver
import threading

import numpy as np
import websockets

from log import log

WS_PORT   = 8768
HTTP_PORT = 8769
_DIR = os.path.dirname(os.path.abspath(__file__))

_mic_queue: queue.Queue = queue.Queue()
_connected = threading.Event()
_replay: list = []  # frames prepended for listen() after a barge-in

# Playback (server -> browser). TTS audio is sent to the browser and played
# through Web Audio so the browser's AEC has a render reference for Strawberry's
# own voice — otherwise echoCancellation can't cancel what it never played.
_websocket = None              # current browser connection (for sending)
_loop = None                   # the ws event loop, for cross-thread sends
_drained = threading.Event()   # set when the browser reports playback finished
_queued_seconds = 0.0          # audio duration sent since begin_playback()


class _SilentHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=_DIR, **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def _http_thread():
    with socketserver.TCPServer(("localhost", HTTP_PORT), _SilentHandler) as httpd:
        httpd.serve_forever()


def _handle_control(message: str):
    """Handle a text control message from the browser."""
    try:
        msg = json.loads(message)
    except (ValueError, TypeError):
        return
    if msg.get("type") == "drained":
        _drained.set()


async def _ws_handler(websocket):
    global _websocket
    _connected.set()
    _websocket = websocket
    log("ws", "browser connected")
    try:
        async for message in websocket:
            if isinstance(message, bytes):
                _mic_queue.put(np.frombuffer(message, dtype=np.float32).copy())
            else:
                _handle_control(message)
    finally:
        _mic_queue.put(None)  # unblock any waiting read
        _websocket = None
        _drained.set()        # unblock any playback waiter on disconnect
        _connected.clear()
        log("ws", "browser disconnected")


def start():
    threading.Thread(target=_http_thread, daemon=True).start()

    async def _serve():
        global _loop
        _loop = asyncio.get_running_loop()
        async with websockets.serve(_ws_handler, "localhost", WS_PORT):
            await asyncio.Future()

    threading.Thread(target=lambda: asyncio.run(_serve()), daemon=True).start()


def wait_connected(timeout: float = 30.0) -> bool:
    return _connected.wait(timeout=timeout)


def replay(frames: list):
    """Prepend captured frames so the next listen() sees them first.

    Example: user says "stop what you're" while the assistant is talking. 
    The barge-in monitor captured those frames in barge_in_buf. 
    We call replay(barge_in_buf) so the next listen() reads "stop what you're" 
    before pulling any new live mic audio — otherwise those
    frames are lost and the user has to repeat themselves.
    """
    global _replay
    _replay = list(frames)


def has_replay() -> bool:
    return bool(_replay)


def drain():
    """Drop stale frames accumulated during TTS (call before listen() when no replay pending)."""
    while True:
        try:
            _mic_queue.get_nowait()
        except queue.Empty:
            break


def get_frame(timeout: float | None = None) -> np.ndarray | None:
    """Return the next mic frame. Drains replay buffer first. Returns None on timeout or disconnect."""
    global _replay
    if _replay:
        return _replay.pop(0)
    try:
        return _mic_queue.get() if timeout is None else _mic_queue.get(timeout=timeout)
    except queue.Empty:
        return None


# --- playback: server -> browser --------------------------------------------

def _schedule_send(payload):
    """Send bytes/str to the browser from a sync thread. No-op if disconnected."""
    ws, loop = _websocket, _loop
    if ws is None or loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(ws.send(payload), loop)
    except Exception:
        pass


def begin_playback():
    """Reset playback state before streaming a new utterance's audio."""
    global _queued_seconds
    _queued_seconds = 0.0
    _drained.clear()


def send_audio(samples, sample_rate: int = 24000):
    """Stream a TTS audio chunk to the browser to play (and use as AEC reference)."""
    global _queued_seconds
    arr = np.ascontiguousarray(np.asarray(samples, dtype=np.float32)).flatten()
    _queued_seconds += len(arr) / sample_rate
    _schedule_send(arr.tobytes())


def flush():
    """Mark end of utterance — the browser reports 'drained' once playback finishes."""
    _schedule_send(json.dumps({"type": "flush"}))


def stop_playback():
    """Cancel any in-progress browser playback (barge-in)."""
    _schedule_send(json.dumps({"type": "stop"}))
    _drained.set()


def queued_seconds() -> float:
    """Audio duration (seconds) sent since the last begin_playback()."""
    return _queued_seconds


def wait_drained(timeout: float | None = None) -> bool:
    """Block until the browser reports playback finished. Returns True if drained."""
    return _drained.wait(timeout=timeout)
