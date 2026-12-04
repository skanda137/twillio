"""Offline tests with a fake model. Needs no keys. Run: python -m unittest -v"""
import asyncio
import unittest
from xml.dom.minidom import parseString

from aiohttp.test_utils import TestClient, TestServer
from twilio.request_validator import RequestValidator

import suspect


class FakeModel:
    def __init__(self, judge_delay=0.0):
        self.judge_delay = judge_delay
        self.system = ""

    async def judge(self, speech):
        await asyncio.sleep(self.judge_delay)
        return [key for key in suspect.CLUES if key in speech] + ["bogus"]

    async def perform(self, system, history):
        self.system = system
        for token in ("I ", "was ", "home."):
            yield token
            await asyncio.sleep(0.01)


async def discard(message):
    pass


class ServerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.validator = RequestValidator("test-token")
        self.memory = suspect.Memory(":memory:")
        self.model = FakeModel()
        app = suspect.create_app(self.model, self.memory, self.validator, "host")
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    def signed(self, url, params):
        return {"X-Twilio-Signature": self.validator.compute_signature(url, params)}

    async def call(self, speeches):
        socket = await self.client.ws_connect("/ws", headers=self.signed("wss://host/ws", {}))
        await socket.send_json({"type": "setup", "direction": "outbound-api", "from": "+1", "to": "+2"})
        for speech in speeches:
            await socket.send_json({"type": "prompt", "voicePrompt": speech, "last": True})
            while not (await socket.receive_json(timeout=2))["last"]:
                pass
        await socket.close()

    async def test_unsigned_request_is_rejected(self):
        response = await self.client.post("/twiml", data={})
        self.assertEqual(response.status, 403)

    async def test_signed_request_returns_valid_twiml(self):
        params = {"CallSid": "x"}
        response = await self.client.post("/twiml", data=params,
                                          headers=self.signed("https://host/twiml", params))
        self.assertEqual(response.status, 200)
        parseString(await response.text())

    async def test_progress_survives_calls_and_unlocks_confession(self):
        player = suspect.player_id("+2")  # outbound: the callee is the player
        await self.call(["keycard"])
        self.assertEqual(self.memory.caught(player), ["keycard"])
        self.assertNotIn(suspect.CONFESSION, self.model.system)
        await self.call(["taxi", "paint"])
        self.assertIn(suspect.CONFESSION, self.model.system)


class CallTest(unittest.IsolatedAsyncioTestCase):
    async def test_interrupt_keeps_only_heard_text(self):
        call = suspect.Call(discard, FakeModel(), suspect.Memory(":memory:"), "p")
        await call.on_prompt("hello")
        await asyncio.sleep(0.005)
        call.on_interrupt("I")
        await asyncio.wait([call.reply])
        self.assertEqual(call.history[-1], {"role": "model", "text": "I"})

    async def test_clue_survives_cancelled_judge(self):
        call = suspect.Call(discard, FakeModel(judge_delay=0.05), suspect.Memory(":memory:"), "p")
        await call.on_prompt("keycard")
        await asyncio.sleep(0.01)
        await call.on_prompt("and more")
        await call.reply
        self.assertEqual(call.caught, ["keycard"])


if __name__ == "__main__":
    unittest.main()
