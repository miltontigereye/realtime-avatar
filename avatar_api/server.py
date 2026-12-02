"""Shared avatar research HTTP and WebSocket API. Run with ./run_api.sh."""

import argparse
import asyncio
import concurrent.futures
import io
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image, UnidentifiedImageError

from .registry import MODELS, ModelManager

SAMPLE_RATE = 24000

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "avatar_api/static"
AURA = ROOT / "research/aura"
DEMO_STATIC = STATIC / "demo"
RUNS = ROOT / "runs/avatar-api"
LOG = logging.getLogger("avatar.api")


class AudioBuffer:
    """Single producer/single consumer PCM queue, bounded in samples, not packet count."""

    def __init__(self, max_seconds=6):
        self.condition = threading.Condition()
        self.parts = deque()
        self.count = self.received = 0
        self.maximum = int(max_seconds * SAMPLE_RATE)
        self.finished = self.cancelled = False

    def feed(self, samples):
        with self.condition:
            if self.finished or self.cancelled:
                raise ValueError("Audio input is already closed")
            if self.count + len(samples) > self.maximum:
                raise ValueError("Audio queue is full; pause capture while the model catches up")
            self.parts.append(samples)
            self.count += len(samples)
            self.received += len(samples)
            self.condition.notify()

    def read(self, size):
        with self.condition:
            self.condition.wait_for(lambda: self.count >= size or self.finished or self.cancelled)
            if self.cancelled or (self.finished and self.count == 0):
                return None
            result = np.zeros(size, dtype=np.float32)
            position = 0
            while self.parts and position < size:
                item = self.parts.popleft()
                take = min(size - position, len(item))
                result[position:position + take] = item[:take]
                position += take
                self.count -= take
                if take < len(item):
                    self.parts.appendleft(item[take:])
            return result

    def finish(self, cancel=False):
        with self.condition:
            self.finished = True
            self.cancelled |= cancel
            if cancel:
                self.parts.clear()
                self.count = 0
            self.condition.notify_all()


class Stream:
    def __init__(self, model, compile_model, image, directory):
        self.id = directory.name
        self.model = model
        self.compile = compile_model
        self.image = image
        self.directory = directory
        self.created = time.monotonic()
        self.connected = self.complete = False
        self.audio = AudioBuffer()
        self.generated_seconds = 0.0
        self.loop = None
        self.out = None

    def emit(self, item):
        if self.audio.cancelled:
            return
        future = asyncio.run_coroutine_threadsafe(self.out.put(item), self.loop)
        while True:
            try:
                future.result(timeout=0.5)
                return
            except concurrent.futures.TimeoutError:
                if self.audio.cancelled:
                    future.cancel()
                    return



def create_app(manager=None, runs=None):
    mutation_lock = asyncio.Lock()

    @web.middleware
    async def serialize_gpu_changes(request, handler):
        # Prevent a create request from reserving the GPU during async unloading.
        if request.method == "POST" and request.path in (
            "/api/sessions", "/api/v1/sessions", "/api/unload", "/api/v1/unload"
        ):
            async with mutation_lock:
                return await handler(request)
        return await handler(request)

    app = web.Application(client_max_size=12 * 1024**2, middlewares=[serialize_gpu_changes])
    manager = manager or ModelManager()
    runs = Path(runs) if runs is not None else RUNS
    public_origin = os.environ.get("AVATAR_PUBLIC_ORIGIN", os.environ.get("AURA_PUBLIC_ORIGIN", "")).rstrip("/")

    async def index(request):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    async def config(request):
        return web.json_response({
            "gpu": manager.gpu_name(),
            "busy": manager.active is not None, "loaded_model": manager.key[0] if manager.key else None,
            "sample_rate": SAMPLE_RATE,
        })

    async def models(request):
        return web.json_response({"models": [model.describe() for model in MODELS.values()]})

    async def demo(request):
        return web.FileResponse(DEMO_STATIC / "index.html")

    async def status(request):
        session = manager.sessions.get(request.match_info["id"])
        if session is None:
            raise web.HTTPNotFound(text="Session unavailable")
        return web.json_response({
            "id": session.id, "model": session.model, "connected": session.connected,
            "complete": session.complete, "cancelled": session.audio.cancelled,
            "active": manager.active is session,
            "received_seconds": session.audio.received / SAMPLE_RATE,
            "generated_seconds": session.generated_seconds,
            "download": f"/api/v1/sessions/{session.id}/video" if session.complete else None,
        })

    async def create_session(request):
        if request.content_length and request.content_length > 12 * 1024**2:
            raise web.HTTPRequestEntityTooLarge(max_size=12 * 1024**2, actual_size=request.content_length)
        if manager.active is not None:
            raise web.HTTPConflict(text="The GPU is busy. Finish or cancel the current session first.")
        if request.content_type != "multipart/form-data":
            raise web.HTTPBadRequest(text="Use multipart/form-data")
        reader = await request.multipart()
        model, compile_model, image_data = "avatar-quality", False, None
        async for field in reader:
            if field.name == "model":
                model = (await field.text()).strip()
            elif field.name == "compile":
                value = await field.text()
                if value not in ("true", "false"):
                    raise web.HTTPBadRequest(text="compile must be true or false")
                compile_model = value == "true"
            elif field.name == "image":
                data = bytearray()
                while chunk := await field.read_chunk():
                    data.extend(chunk)
                    if len(data) > 10 * 1024**2:
                        raise web.HTTPBadRequest(text="Choose a portrait smaller than 10 MB.")
                image_data = bytes(data)
        if model not in MODELS:
            raise web.HTTPBadRequest(text="Unknown model")
        if compile_model and not MODELS[model].compile:
            raise web.HTTPBadRequest(text=f"Compilation is unavailable for {model}.")
        try:
            if image_data is None:
                image_data = (AURA / "demo/portrait.jpg").read_bytes()
            with Image.open(io.BytesIO(image_data)) as image:
                if image.width * image.height > 24_000_000:
                    raise web.HTTPBadRequest(text="Choose a portrait below 24 megapixels.")
                image = image.convert("RGB")
                image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise web.HTTPBadRequest(text="Please choose a valid PNG, JPEG, or WebP portrait.")
        if manager.active is not None:
            raise web.HTTPConflict(text="The GPU is busy.")
        directory = runs / uuid.uuid4().hex
        directory.mkdir(parents=True)
        path = directory / "portrait.jpg"
        image.save(path, quality=95)
        session = Stream(model, compile_model, path, directory)
        manager.sessions[session.id] = session
        manager.active = session
        return web.json_response({"id": session.id, "websocket": f"/api/v1/sessions/{session.id}/stream"})

    async def socket(request):
        session = manager.sessions.get(request.match_info["id"])
        if session is None or manager.active is not session or session.connected:
            raise web.HTTPNotFound(text="Session unavailable")
        origin = request.headers.get("Origin")
        allowed_origins = {f"{request.scheme}://{request.host}"}
        if public_origin:
            allowed_origins.add(public_origin)
        if origin and origin not in allowed_origins:
            raise web.HTTPForbidden(text="Open the demo from the same origin as the server.")
        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=65536)
        await ws.prepare(request)
        session.connected = True
        session.loop = asyncio.get_running_loop()
        session.out = asyncio.Queue(maxsize=128)

        async def sender():
            while True:
                item = await session.out.get()
                if item is None:
                    return
                if isinstance(item, bytes):
                    await ws.send_bytes(item)
                else:
                    await ws.send_json(item)

        sending = asyncio.create_task(sender())
        worker = session.loop.run_in_executor(manager.executor, manager.run, session)

        async def receive():
            async for message in ws:
                if message.type == WSMsgType.BINARY:
                    if len(message.data) % 4 or not message.data:
                        raise ValueError("Invalid PCM packet")
                    samples = np.frombuffer(message.data, dtype="<f4").copy()
                    if not np.isfinite(samples).all():
                        raise ValueError("PCM samples must be finite")
                    session.audio.feed(np.clip(samples, -1, 1))
                    await session.out.put({
                        "type": "buffer", "received_seconds": session.audio.received / SAMPLE_RATE,
                        "generated_seconds": session.generated_seconds,
                    })
                elif message.type == WSMsgType.TEXT:
                    command = json.loads(message.data)
                    if not isinstance(command, dict) or command.get("type") not in ("finish", "cancel"):
                        raise ValueError("Unknown stream command")
                    if command.get("type") == "finish":
                        session.audio.finish()
                    elif command.get("type") == "cancel":
                        session.audio.finish(cancel=True)
                        return
                elif message.type == WSMsgType.ERROR:
                    break

        receiving = asyncio.create_task(receive())
        try:
            done, _ = await asyncio.wait((worker, receiving, sending), return_when=asyncio.FIRST_COMPLETED)
            if receiving in done or sending in done:
                session.audio.finish(cancel=True)
                for task in (receiving, sending):
                    if task.done() and not task.cancelled() and task.exception():
                        LOG.warning("Client stream ended: %s", task.exception())
                # CUDA work cannot be interrupted midway. Keep the GPU reserved until
                # the worker has closed its caches, pipes, and encoder process.
                await asyncio.shield(worker)
            else:
                await worker
                await session.out.put(None)
                await sending
        finally:
            session.audio.finish(cancel=not session.complete)
            receiving.cancel()
            sending.cancel()
            await asyncio.gather(receiving, sending, return_exceptions=True)
            if manager.active is session:
                manager.active = None
            await ws.close()
        return ws

    async def download(request):
        session = manager.sessions.get(request.match_info["id"])
        if not session or not session.complete:
            raise web.HTTPNotFound(text="This session has no completed video.")
        return web.FileResponse(session.directory / "stream.mp4", headers={
            "Content-Disposition": f'attachment; filename="{session.model}-{session.id[:8]}.mp4"'
        })

    async def unload(request):
        if manager.active is not None:
            raise web.HTTPConflict(text="Stop the current stream before releasing the GPU.")
        await asyncio.get_running_loop().run_in_executor(manager.executor, manager.unload)
        return web.json_response({"ok": True})

    async def cancel_pending(request):
        session = manager.sessions.get(request.match_info["id"])
        if session is None:
            raise web.HTTPNotFound()
        session.audio.finish(cancel=True)
        if not session.connected and manager.active is session:
            manager.active = None
        return web.json_response({"ok": True})

    async def sample_portrait(request):
        return web.FileResponse(AURA / "demo/portrait.jpg")

    async def sample_speech(request):
        return web.FileResponse(AURA / "demo/speech.wav")

    async def maintenance(app):
        async def expire():
            while True:
                await asyncio.sleep(10)
                session = manager.active
                if session and not session.connected and time.monotonic() - session.created > 60:
                    session.audio.finish(cancel=True)
                    manager.active = None
        task = asyncio.create_task(expire())
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if manager.active:
            manager.active.audio.finish(cancel=True)
        await asyncio.get_running_loop().run_in_executor(manager.executor, manager.unload)
        manager.executor.shutdown(wait=True)

    app.cleanup_ctx.append(maintenance)
    app.router.add_get("/", index)
    app.router.add_get("/api/config", config)
    app.router.add_post("/api/sessions", create_session)
    app.router.add_delete("/api/sessions/{id}", cancel_pending)
    app.router.add_get("/api/sessions/{id}/stream", socket)
    app.router.add_get("/api/sessions/{id}/video", download)
    app.router.add_post("/api/unload", unload)
    app.router.add_get("/sample/portrait.jpg", sample_portrait)
    app.router.add_get("/sample/speech.wav", sample_speech)
    app.router.add_get("/demo", demo)
    for prefix in ("/api/v1",):
        app.router.add_get(prefix + "/config", config)
        app.router.add_get(prefix + "/models", models)
        app.router.add_post(prefix + "/sessions", create_session)
        app.router.add_get(prefix + "/sessions/{id}", status)
        app.router.add_delete(prefix + "/sessions/{id}", cancel_pending)
        app.router.add_get(prefix + "/sessions/{id}/stream", socket)
        app.router.add_get(prefix + "/sessions/{id}/video", download)
        app.router.add_post(prefix + "/unload", unload)
    app.router.add_static("/static", DEMO_STATIC)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    RUNS.mkdir(parents=True, exist_ok=True)
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
