"""Real-time full-duplex 12.5 Hz WebSocket server for Hibiki-Zero in Google Colab.

Reuses an already-loaded `HibikiBundle` in GPU VRAM so code edits can be hot-reloaded
via `!git pull` + `importlib.reload()` in ~2 seconds without reloading the 3B weights.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import secrets
import socket
import threading
import time
import traceback
from typing import Optional
from urllib.parse import parse_qs

from aiohttp import WSMsgType, web
import numpy as np
import torch

from . import engine

HTML_PATH = Path(__file__).parent / "live_ui.html"
MAX_CONTEXT_FRAMES = 3900  # Hibiki-Zero context is 4096 frames (~5.4 min @ 12.5 Hz)


def _find_free_port(preferred: int = 8998) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _open_gradio_tunnel(port: int, share_token: Optional[str] = None) -> tuple[str, object]:
    """Opens a public HTTPS/WSS *.gradio.live tunnel pointing to 127.0.0.1:<port>."""
    token = share_token or secrets.token_urlsafe(32)

    # Try gradio.tunneling.Tunnel first so we hold a handle we can cleanly kill on reload
    try:
        import gradio.networking as gr_net

        fn = gr_net.setup_tunnel
        params = list(inspect.signature(fn).parameters.keys())
        kwargs = {
            "local_host": "127.0.0.1",
            "local_port": port,
            "share_token": token,
            "share_server_address": None,
        }
        filtered = {k: v for k, v in kwargs.items() if k in params}
        public_url = fn(**filtered)
        return public_url, None
    except Exception as first_err:
        print(f"[hibiki_demo] gradio.networking.setup_tunnel failed ({first_err}), trying Tunnel...")
        from gradio.tunneling import Tunnel

        tunnel = Tunnel("127.0.0.1", port, token)
        public_url = tunnel.start_tunnel()
        return public_url, tunnel


class _LiveServerHandle:
    """Manages the background aiohttp server thread so hot-reloads cleanly replace it."""

    def __init__(self, bundle: engine.HibikiBundle, port: int):
        self.bundle = bundle
        self.port = port
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None
        self.ready_event = threading.Event()
        self.startup_error: Optional[BaseException] = None
        self.stop_event: Optional[asyncio.Event] = None
        self.public_url: Optional[str] = None
        self.tunnel_obj: object = None
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hibiki-gpu")
        self._session_lock = asyncio.Lock()

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/ws", self._handle_ws)
        return app

    async def _handle_index(self, request: web.Request) -> web.Response:
        html = HTML_PATH.read_text(encoding="utf-8")
        return web.Response(text=html, content_type="text/html")

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)

        qs = parse_qs(request.query_string)
        temp_audio = float(qs.get("temp", ["0.8"])[0])
        temp_text = float(qs.get("temp_text", ["0.5"])[0])

        # Only one active GPU streaming session at a time (shared mimi/lm_model state)
        if self._session_lock.locked():
            await ws.send_json(
                {
                    "type": "status",
                    "state": "busy",
                    "message": "Another live tab is active; waiting for it to close...",
                }
            )

        async with self._session_lock:
            await self._run_live_session(ws, temp_audio=temp_audio, temp_text=temp_text)

        return ws

    async def _run_live_session(
        self,
        ws: web.WebSocketResponse,
        temp_audio: float,
        temp_text: float,
    ) -> None:
        bundle = self.bundle
        frame_size = bundle.frame_size
        sample_rate = bundle.sample_rate
        other_q = getattr(bundle.lm_model, "other_codebooks", None)
        dep_q = getattr(bundle.lm_model, "dep_q", None)

        if other_q is not None and dep_q is not None:
            needed_q = max(int(other_q), int(dep_q))
            if getattr(bundle.mimi, "num_codebooks", None) != needed_q:
                bundle.mimi.set_num_codebooks(needed_q)

        # Bounded queue prevents unbounded latency buildup on brief network bursts
        in_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=12)
        reset_requested = asyncio.Event()
        stop_flag = False
        loop = asyncio.get_running_loop()

        # State owned strictly by the single GPU worker thread
        worker_state: dict = {
            "lm_gen": None,
            "mimi_cm": None,
            "lm_cm": None,
            "frame_idx": 0,
            "wait_frames": 0,
            "session_t0": time.perf_counter(),
        }

        def _open_streaming_sync():
            _close_streaming_sync()
            lm_gen = engine._build_lm_gen(bundle, temp_audio=temp_audio, temp_text=temp_text)
            mimi_cm = bundle.mimi.streaming(1)
            lm_cm = lm_gen.streaming(1)
            mimi_cm.__enter__()
            try:
                lm_cm.__enter__()
            except Exception:
                mimi_cm.__exit__(None, None, None)
                raise
            worker_state["lm_gen"] = lm_gen
            worker_state["mimi_cm"] = mimi_cm
            worker_state["lm_cm"] = lm_cm
            worker_state["frame_idx"] = 0
            worker_state["wait_frames"] = 0
            worker_state["session_t0"] = time.perf_counter()

        def _close_streaming_sync():
            lm_cm = worker_state.get("lm_cm")
            mimi_cm = worker_state.get("mimi_cm")
            worker_state["lm_cm"] = None
            worker_state["mimi_cm"] = None
            worker_state["lm_gen"] = None
            if lm_cm is not None:
                try:
                    lm_cm.__exit__(None, None, None)
                except Exception:
                    pass
            if mimi_cm is not None:
                try:
                    mimi_cm.__exit__(None, None, None)
                except Exception:
                    pass

        def _step_one_frame_sync(raw_pcm_bytes: bytes):
            t0 = time.perf_counter()
            pcm_i16 = np.frombuffer(raw_pcm_bytes, dtype=np.int16)
            if len(pcm_i16) < frame_size:
                pcm_i16 = np.pad(pcm_i16, (0, frame_size - len(pcm_i16)))
            elif len(pcm_i16) > frame_size:
                pcm_i16 = pcm_i16[:frame_size]

            chunk_f32 = pcm_i16.astype(np.float32) / 32768.0
            chunk_tensor = (
                torch.from_numpy(chunk_f32)
                .to(device=bundle.device, dtype=torch.float32)
                .view(1, 1, frame_size)
            )

            with torch.no_grad():
                codes = bundle.mimi.encode(chunk_tensor)
                if other_q is not None and codes.shape[1] > int(other_q):
                    codes = codes[:, : int(other_q)]

                tokens = worker_state["lm_gen"].step(codes)
                worker_state["frame_idx"] += 1

                if tokens is None:
                    out_bytes = np.zeros(frame_size, dtype=np.int16).tobytes()
                    step_ms = (time.perf_counter() - t0) * 1000.0
                    return out_bytes, None, step_ms, worker_state["frame_idx"], worker_state["wait_frames"]

                audio_tokens = tokens[:, 1:]
                pcm_out = bundle.mimi.decode(audio_tokens)
                pcm_np = pcm_out[0, 0].detach().cpu().float().numpy()
                out_i16 = (np.clip(pcm_np, -1.0, 1.0) * 32767.0).astype(np.int16)
                out_bytes = out_i16.tobytes()

                text_token_id = int(tokens[0, 0, 0].item())
                piece = None
                if text_token_id not in (0, 3):
                    piece = bundle.text_tokenizer.id_to_piece(text_token_id).replace("▁", " ")
                else:
                    worker_state["wait_frames"] += 1

            step_ms = (time.perf_counter() - t0) * 1000.0
            return out_bytes, piece, step_ms, worker_state["frame_idx"], worker_state["wait_frames"]

        async def _reader():
            nonlocal stop_flag, temp_audio, temp_text
            try:
                async for msg in ws:
                    if msg.type == WSMsgType.BINARY:
                        if in_queue.full():
                            try:
                                in_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        await in_queue.put(msg.data)
                    elif msg.type == WSMsgType.TEXT:
                        try:
                            payload = json.loads(msg.data)
                        except Exception:
                            continue
                        cmd = payload.get("type")
                        if cmd == "reset":
                            if "temp" in payload:
                                temp_audio = float(payload["temp"])
                            if "temp_text" in payload:
                                temp_text = float(payload["temp_text"])
                            # Drain queued old audio and trigger KV-cache reset
                            while not in_queue.empty():
                                try:
                                    in_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            reset_requested.set()
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        break
            finally:
                stop_flag = True
                try:
                    in_queue.put_nowait(None)
                except asyncio.QueueFull:
                    try:
                        in_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    await in_queue.put(None)

        async def _processor():
            await loop.run_in_executor(self._gpu_executor, _open_streaming_sync)
            await ws.send_json(
                {
                    "type": "ready",
                    "sample_rate": sample_rate,
                    "frame_size": frame_size,
                    "max_context_frames": MAX_CONTEXT_FRAMES,
                }
            )

            while not stop_flag:
                if reset_requested.is_set():
                    reset_requested.clear()
                    await loop.run_in_executor(self._gpu_executor, _open_streaming_sync)
                    await ws.send_json({"type": "reset_ack"})
                    continue

                raw_chunk = await in_queue.get()
                if raw_chunk is None:
                    break

                # Auto-reset cleanly before hitting Hibiki-Zero's 4096-frame context window
                if worker_state["frame_idx"] >= MAX_CONTEXT_FRAMES:
                    await loop.run_in_executor(self._gpu_executor, _open_streaming_sync)
                    await ws.send_json(
                        {
                            "type": "status",
                            "state": "context_reset",
                            "message": "Reached 5-minute context window — KV cache reset automatically.",
                        }
                    )

                out_bytes, piece, step_ms, frame_idx, wait_frames = await loop.run_in_executor(
                    self._gpu_executor, _step_one_frame_sync, raw_chunk
                )

                if ws.closed:
                    break

                await ws.send_bytes(out_bytes)
                elapsed_s = frame_idx * (frame_size / sample_rate)
                if piece is not None:
                    await ws.send_json(
                        {
                            "type": "token",
                            "text": piece,
                            "t": round(elapsed_s, 2),
                            "step_ms": round(step_ms, 1),
                            "frames": frame_idx,
                        }
                    )
                elif frame_idx % 5 == 0:
                    await ws.send_json(
                        {
                            "type": "stats",
                            "t": round(elapsed_s, 2),
                            "step_ms": round(step_ms, 1),
                            "frames": frame_idx,
                            "wait_frames": wait_frames,
                        }
                    )

        try:
            reader_task = asyncio.create_task(_reader())
            proc_task = asyncio.create_task(_processor())
            done, pending = await asyncio.wait(
                [reader_task, proc_task], return_when=asyncio.FIRST_EXCEPTION
            )
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, asyncio.CancelledError):
                    raise exc
        except Exception:
            tb = traceback.format_exc()
            print(tb)
            if not ws.closed:
                try:
                    await ws.send_json({"type": "error", "message": tb})
                except Exception:
                    pass
        finally:
            await loop.run_in_executor(self._gpu_executor, _close_streaming_sync)

    def start(self, share: bool = True, share_token: Optional[str] = None) -> str:
        def _thread_main():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.loop = loop
            self.stop_event = asyncio.Event()

            async def _serve():
                app = self._build_app()
                runner = web.AppRunner(app, access_log=None)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", self.port)
                await site.start()
                self.ready_event.set()
                await self.stop_event.wait()
                await runner.cleanup()

            try:
                loop.run_until_complete(_serve())
            except BaseException as exc:
                self.startup_error = exc
                self.ready_event.set()
            finally:
                loop.close()

        self.thread = threading.Thread(target=_thread_main, name="hibiki-live-ws", daemon=True)
        self.thread.start()
        self.ready_event.wait(timeout=15.0)
        if self.startup_error is not None:
            raise self.startup_error

        local_url = f"http://127.0.0.1:{self.port}"
        if share:
            self.public_url, self.tunnel_obj = _open_gradio_tunnel(
                self.port, share_token=share_token
            )
            return self.public_url
        self.public_url = local_url
        return local_url

    def stop(self) -> None:
        if self.tunnel_obj is not None and hasattr(self.tunnel_obj, "kill"):
            try:
                self.tunnel_obj.kill()
            except Exception:
                pass
        if self.loop is not None and self.stop_event is not None and not self.loop.is_closed():
            try:
                self.loop.call_soon_threadsafe(self.stop_event.set)
            except Exception:
                pass
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        self._gpu_executor.shutdown(wait=False)


def stop_live_server(bundle: engine.HibikiBundle) -> None:
    """Stops any live server previously attached to `bundle`."""
    prev = getattr(bundle, "_live_server_handle", None)
    if prev is not None:
        try:
            prev.stop()
        except Exception:
            pass
        setattr(bundle, "_live_server_handle", None)


def start_live_server(
    bundle: engine.HibikiBundle,
    port: Optional[int] = None,
    share: bool = True,
    share_token: Optional[str] = None,
):
    """Starts (or hot-restarts) the continuous live simultaneous translation web server."""
    stop_live_server(bundle)
    chosen_port = port or _find_free_port(8998)
    handle = _LiveServerHandle(bundle=bundle, port=chosen_port)
    url = handle.start(share=share, share_token=share_token)
    setattr(bundle, "_live_server_handle", handle)

    print("=" * 72)
    print(f"🎙️  Hibiki-Zero LIVE Simultaneous Translation is running!")
    print(f"👉  Open in a new browser tab: {url}")
    print("🎧  Tip: Use headphones so the mic doesn't re-capture the English output.")
    print("=" * 72)

    try:
        from IPython.display import HTML, display

        display(
            HTML(
                f"""
                <div style="padding:14px 18px;border-radius:10px;background:#0f172a;color:#f8fafc;
                            font-family:system-ui,sans-serif;border:1px solid #334155;max-width:680px;">
                  <div style="font-size:16px;font-weight:600;margin-bottom:6px;">
                    🎙️ Hibiki-Zero Live Simultaneous Translator Ready
                  </div>
                  <div style="font-size:13px;color:#cbd5e1;margin-bottom:10px;">
                    Open in a normal browser tab so your microphone works seamlessly (use headphones to avoid echo):
                  </div>
                  <a href="{url}" target="_blank" rel="noopener"
                     style="display:inline-block;padding:8px 16px;border-radius:8px;background:#2563eb;
                            color:#ffffff;text-decoration:none;font-weight:600;font-size:14px;">
                    Open Live Demo → {url}
                  </a>
                </div>
                """
            )
        )
    except Exception:
        pass

    return handle
