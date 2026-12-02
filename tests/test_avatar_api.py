"""CPU contract checks for the shared research API and backend dispatch."""
import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from avatar_api.registry import ModelManager
from avatar_api.server import create_app


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.manager = ModelManager()
        self.client = TestClient(TestServer(create_app(self.manager, self.directory.name)))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        self.directory.cleanup()

    async def create(self, model="avatar-quality", compile="false", path="/api/v1/sessions"):
        image = io.BytesIO()
        Image.new("RGB", (32, 32)).save(image, format="PNG")
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field("compile", compile)
        form.add_field("image", image.getvalue(), filename="portrait.png")
        return await self.client.post(path, data=form)

    async def test_discovery_home_and_demo(self):
        models = await (await self.client.get("/api/v1/models")).json()
        # Single deployed model, shown by its real name (user decision 2026-12-03); internals stay private.
        self.assertEqual([m["id"] for m in models["models"]], ["avatar-quality"])
        self.assertEqual(models["models"][0]["name"], "AURA-5B")
        self.assertEqual(models["models"][0]["engine"], "2-step student")
        self.assertTrue(all("research" not in model and "backend_model" not in model for model in models["models"]))
        self.assertNotIn("research/", json.dumps(models))
        self.assertIsNone(self.manager.backend)
        home = await (await self.client.get("/")).text()
        self.assertIn("Complete Python streaming client", home)
        self.assertNotIn("avatar-fast", home)
        self.assertNotIn("research/aura", home)
        demo = await (await self.client.get("/demo")).text()
        self.assertIn("Start microphone", demo)
        js = await (await self.client.get("/static/app.js")).text()
        self.assertIn("/api/v1/sessions", js)
        self.assertNotIn("research/aura", js)
        self.assertIn("/api/v1/models", js)
        self.assertIn("AURA-5B", demo)
        self.assertNotIn("avatar-fast", demo)
        self.assertEqual((await self.client.get("/demos/aura")).status, 404)

    async def test_validation_does_not_reserve_worker(self):
        for model, compile in (("missing", "false"), ("avatar-quality", "true"), ("avatar-quality", "yes"), ("avatar-fast", "false")):
            self.assertEqual((await self.create(model, compile)).status, 400)
        self.assertEqual((await self.client.post("/api/v1/sessions", json={})).status, 400)
        self.assertIsNone(self.manager.active)

    async def test_versioned_and_legacy_share_reservation(self):
        first = await (await self.create()).json()
        self.assertTrue(first["websocket"].startswith("/api/v1/"))
        self.assertEqual((await self.create(path="/api/sessions")).status, 409)
        status = await (await self.client.get(f"/api/v1/sessions/{first['id']}")).json()
        self.assertEqual(status["model"], "avatar-quality")
        self.assertNotIn("research/", json.dumps(status))
        self.assertTrue(status["active"])
        self.assertFalse(status["complete"])
        self.assertEqual((await self.client.get(f"/api/v1/sessions/{first['id']}/video")).status, 404)
        self.assertEqual((await self.client.delete(f"/api/v1/sessions/{first['id']}")).status, 200)
        self.assertEqual((await self.create(model="avatar-quality")).status, 200)

    async def test_backend_stream_done_and_download(self):
        class FakeBackend:
            def run(self, session):
                session.emit({"type": "ready", "sample_rate": 24000})
                while session.audio.read(24000) is not None:
                    pass
                (session.directory / "stream.mp4").write_bytes(b"fake-mp4")
                session.complete = True
                session.emit({"type": "done", "download": f"/api/v1/sessions/{session.id}/video"})
            def unload(self):
                pass

        with patch.dict("avatar_api.registry.BACKENDS", {"aura": FakeBackend}):
            session = await (await self.create()).json()
            async with self.client.ws_connect(session["websocket"]) as socket:
                self.assertEqual((await socket.receive_json())["type"], "ready")
                await socket.send_bytes(b"\x00" * 400)
                self.assertEqual((await socket.receive_json())["type"], "buffer")
                await socket.send_json({"type": "finish"})
                done = await socket.receive_json()
                self.assertEqual(done["type"], "done")
                await socket.receive()
            self.assertEqual(await (await self.client.get(done["download"])).read(), b"fake-mp4")
            self.assertIsNone(self.manager.active)

    async def test_wrong_origin_does_not_consume_session(self):
        session = await (await self.create()).json()
        with self.assertRaises(aiohttp.WSServerHandshakeError) as raised:
            await self.client.ws_connect(session["websocket"], headers={"Origin": "https://wrong.example"})
        self.assertEqual(raised.exception.status, 403)
        self.assertFalse(self.manager.active.connected)

    async def test_unload_serializes_new_reservations(self):
        import threading
        started = threading.Event()
        release = threading.Event()
        original = self.manager.unload
        def slow_unload():
            started.set()
            release.wait(timeout=2)
            original()
        with patch.object(self.manager, "unload", slow_unload):
            unload = asyncio.create_task(self.client.post("/api/v1/unload"))
            await asyncio.to_thread(started.wait, 2)
            creating = asyncio.create_task(self.create())
            await asyncio.sleep(.02)
            self.assertIsNone(self.manager.active)
            release.set()
            self.assertEqual((await unload).status, 200)
            self.assertEqual((await creating).status, 200)


if __name__ == "__main__":
    unittest.main()
