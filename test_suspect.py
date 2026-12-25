"""Offline tests with a fake model. Needs no keys. Run: python -m unittest -v"""
import asyncio
import unittest
from unittest import mock
from xml.dom.minidom import parseString

from aiohttp.test_utils import TestClient, TestServer
from twilio.request_validator import RequestValidator

import suspect

KEY = b"test-player-key"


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
        app = suspect.create_app(self.model, self.memory, self.validator, "host", KEY)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    def signed(self, url, params):
        return {"X-Twilio-Signature": self.validator.compute_signature(url, params)}

    async def call(self, speeches, direction="outbound-api"):
        socket = await self.client.ws_connect("/ws", headers=self.signed("wss://host/ws", {}))
        await socket.send_json({"type": "setup", "direction": direction, "from": "+1", "to": "+2"})
        for speech in speeches:
            await socket.send_json({"type": "prompt", "voicePrompt": speech, "last": True})
            while not is_marlow_end(await socket.receive_json(timeout=2)):
                pass  # the sergeant's reply, if any, follows Marlow's and is skipped here
        await socket.close()

    async def test_unsigned_request_is_rejected(self):
        response = await self.client.post("/twiml", data={})
        self.assertEqual(response.status, 403)

    async def twiml_relay(self, params):
        response = await self.client.post("/twiml", data=params,
                                          headers=self.signed("https://host/twiml", params))
        self.assertEqual(response.status, 200)
        return parseString(await response.text()).getElementsByTagName("ConversationRelay")[0]

    async def test_signed_request_returns_two_voices_and_marlow_answering(self):
        relay = await self.twiml_relay({"CallSid": "x", "Direction": "inbound", "From": "+1", "To": "+2"})
        self.assertEqual(relay.getAttribute("welcomeGreeting"), suspect.GREETING)
        self.assertEqual((relay.getAttribute("ttsProvider"), relay.getAttribute("voice")), suspect.MARLOW_TTS)
        language = relay.getElementsByTagName("Language")[0]
        self.assertEqual(language.getAttribute("code"), suspect.SERGEANT_LANG)
        self.assertEqual((language.getAttribute("ttsProvider"), language.getAttribute("voice")), suspect.SERGEANT_TTS)

    async def test_returning_caller_is_recognised(self):
        self.memory.save(suspect.player_id(KEY, "+2"), ["keycard"])  # outbound: the callee is the player
        relay = await self.twiml_relay({"Direction": "outbound-api", "From": "+1", "To": "+2"})
        self.assertEqual(relay.getAttribute("welcomeGreeting"), suspect.GREETING_AGAIN)
        relay = await self.twiml_relay({"Direction": "inbound", "From": "+1", "To": "+2"})
        self.assertEqual(relay.getAttribute("welcomeGreeting"), suspect.GREETING)  # inbound: the caller +1 is new

    async def test_progress_survives_calls_and_unlocks_confession(self):
        player = suspect.player_id(KEY, "+2")  # outbound: the callee is the player
        await self.call(["keycard"])
        self.assertEqual(self.memory.caught(player), ["keycard"])
        self.assertNotIn(suspect.CONFESSION, self.model.system)
        await self.call(["taxi", "paint"])
        self.assertIn(suspect.CONFESSION, self.model.system)
        for _, excuse, _ in suspect.CLUES.values():
            self.assertNotIn(excuse, self.model.system)
        self.assertNotIn(suspect.COVER_STORY, self.model.system)

    async def test_twiml_and_relay_derive_the_same_player(self):
        for direction, number in (("inbound", "+1"), ("outbound-api", "+2")):
            with mock.patch.object(self.memory, "caught", wraps=self.memory.caught) as caught, \
                    mock.patch.object(self.memory, "register_call", wraps=self.memory.register_call) as registered:
                await self.twiml_relay({"Direction": direction, "From": "+1", "To": "+2"})
                await self.call(["hello"], direction)
            seen = {c.args[0] for c in caught.call_args_list + registered.call_args_list}
            self.assertEqual(seen, {suspect.player_id(KEY, number)}, direction)
        self.assertNotEqual(suspect.player_id(KEY, "+1"), suspect.player_id(b"another-key", "+1"))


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

    async def test_new_clue_discards_held_draft(self):
        model, sent = DraftModel(judge_delay=0.05), []
        call = suspect.Call(collect(sent), model, suspect.Memory(":memory:"), "p")
        with self.assertLogs("suspect", "INFO") as logs:
            await call.on_prompt("keycard")
            await call.reply
        self.assertEqual(model.drafts, 2)
        self.assertEqual(marlow_said(sent), "draft2 done.")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line(["keycard"], first=False)])
        self.assertEqual(call.history[-1], {"role": "model", "text": "draft2 done."})
        self.assertTrue(any("reply restarted" in line for line in logs.output))

    async def test_interrupt_while_draft_held_sends_nothing(self):
        sent = []
        call = suspect.Call(collect(sent), DraftModel(judge_delay=0.05), suspect.Memory(":memory:"), "p")
        await call.on_prompt("hello")
        await asyncio.sleep(0.03)  # draft finished and held, judge still running
        call.on_interrupt("")
        await asyncio.wait([call.reply])
        self.assertTrue(call.reply.cancelled())
        self.assertEqual(sent, [])
        self.assertEqual(call.history, [{"role": "user", "text": "hello"}])


class SymbolModel(FakeModel):
    async def perform(self, system, history):
        for token in ("No, more like ", "*aaa", "gh*", "**", " fine."):
            yield token


class SpokenTextTest(unittest.IsolatedAsyncioTestCase):
    async def test_markdown_symbols_never_reach_twilio_or_history(self):
        sent = []
        call = suspect.Call(collect(sent), SymbolModel(), suspect.Memory(":memory:"), "p")
        await call.on_prompt("hello")
        await call.reply
        self.assertEqual(marlow_said(sent), "No, more like aaagh fine.")
        marlow = [m for m in sent if "lang" not in m]
        self.assertTrue(all(m["token"] for m in marlow[:-1]))  # symbol-only tokens are dropped, not sent empty
        self.assertEqual(call.history[-1], {"role": "model", "text": marlow_said(sent)})


class StagedCluesTest(unittest.IsolatedAsyncioTestCase):
    def call(self, sent, caught=()):
        memory = suspect.Memory(":memory:")
        if caught:
            memory.save("p", list(caught))
        return suspect.Call(collect(sent), FakeModel(), memory, "p")

    async def turn(self, call, speech):
        await call.on_prompt(speech)
        await call.reply

    async def test_out_of_order_clue_is_ignored(self):
        call = self.call([])
        await self.turn(call, "taxi")
        self.assertEqual(call.caught, [])
        await self.turn(call, "paint and keycard")
        self.assertEqual(call.caught, ["keycard"])
        await self.turn(call, "taxi and paint")
        self.assertEqual(call.caught, ["keycard", "taxi", "paint"])

    def test_no_line_ever_reveals_a_locked_clue(self):
        keys = list(suspect.CLUES)
        for line in (suspect.GREETING, suspect.GREETING_AGAIN):
            for key in keys:
                self.assertNotIn(told(key), line)
        for done in range(len(keys)):
            for line in (suspect.lead_line(keys[:done], first=True), suspect.lead_line(keys[:done], first=False),
                         suspect.nudge_line(keys[:done])):
                self.assertIn(told(keys[done]), line)
                for key in keys[:done] + keys[done + 1:]:
                    self.assertNotIn(told(key), line)

    async def test_first_lead_follows_marlows_first_reply_in_the_sergeants_voice(self):
        sent = []
        call = self.call(sent)
        await self.turn(call, "hello")
        self.assertEqual(sent[-2], {"type": "text", "token": "", "last": True})  # Marlow's reply ends first
        self.assertEqual(sent[-1], {"type": "text", "token": suspect.lead_line([], first=True), "last": True,
                                    "lang": suspect.SERGEANT_LANG})
        self.assertNotIn("Sergeant", " ".join(turn["text"] for turn in call.history))

    async def test_returning_players_first_lead_recaps_progress(self):
        sent = []
        call = self.call(sent, caught=["keycard"])
        await self.turn(call, "hello")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line(["keycard"], first=True)])
        self.assertIn("1 of 3", sergeant_said(sent)[0])

    async def test_unlock_sends_next_lead_once(self):
        sent = []
        call = self.call(sent)
        await self.turn(call, "hello")
        sent.clear()
        await self.turn(call, "keycard")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line(["keycard"], first=False)])
        sent.clear()
        await self.turn(call, "hello")
        self.assertEqual(sergeant_said(sent), [])

    async def test_lead_resent_after_interrupt_during_sergeant(self):
        sent = []
        call = self.call(sent)
        await self.turn(call, "keycard")
        call.on_interrupt("Sergeant Hale. Good")  # cut off during the sergeant's reply
        self.assertEqual(call.history[-1], {"role": "model", "text": "I was home."})  # Marlow was heard in full
        sent.clear()
        await self.turn(call, "hello")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line(["keycard"], first=False)])
        sent.clear()
        await self.turn(call, "and again")
        self.assertEqual(sergeant_said(sent), [])

    async def test_interrupt_of_marlow_with_sergeant_queued_trims_marlow(self):
        sent = []
        call = self.call(sent)
        await self.turn(call, "hello")
        call.on_interrupt("I was")
        self.assertEqual(call.history[-1], {"role": "model", "text": "I was"})

    async def test_lead_sent_after_turn_cancelled_before_it(self):
        sent = []
        call = self.call(sent)
        await call.on_prompt("keycard")
        await asyncio.sleep(0.005)  # Marlow mid-reply, sergeant line not yet sent
        call.on_interrupt("I")
        await asyncio.wait([call.reply])
        self.assertEqual(sergeant_said(sent), [])
        await self.turn(call, "hello")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line(["keycard"], first=False)])

    async def test_sergeant_nudges_after_stalled_turns(self):
        sent = []
        call = self.call(sent)
        await self.turn(call, "hello")  # first lead sent
        for _ in range(suspect.NUDGE_AFTER - 1):
            await self.turn(call, "where were you")
        self.assertEqual(sergeant_said(sent), [suspect.lead_line([], first=True)])
        await self.turn(call, "where were you")
        self.assertEqual(sergeant_said(sent)[-1], suspect.nudge_line([]))

    async def test_final_clue_closes_the_case_with_a_score(self):
        sent = []
        call = self.call(sent, caught=["keycard", "taxi"])
        await self.turn(call, "hello")
        await self.turn(call, "paint")
        self.assertEqual(call.caught, list(suspect.CLUES))
        self.assertEqual(sergeant_said(sent)[-1], suspect.closing_line(2))
        self.assertIn("Case closed in 2 questions", sergeant_said(sent)[-1])

    async def test_model_failure_is_answered_and_speech_kept(self):
        sent = []
        call = suspect.Call(collect(sent), FlakyModel(), suspect.Memory(":memory:"), "p")
        with self.assertLogs("suspect", "ERROR"):
            await self.turn(call, "keycard")
        self.assertEqual(sent, [{"type": "text", "token": suspect.BAD_LINE, "last": True}])
        await self.turn(call, "did you hear me")
        self.assertEqual(call.caught, ["keycard"])  # the unheard clue was judged on the next turn

    async def test_slow_model_times_out_like_a_failure_and_speech_kept(self):
        sent = []
        call = suspect.Call(collect(sent), SlowModel(), suspect.Memory(":memory:"), "p")
        with mock.patch.object(suspect, "MODEL_TIMEOUT_S", 0.05), self.assertLogs("suspect", "ERROR") as logs:
            await self.turn(call, "keycard")
        self.assertIn("model call failed: judge (TimeoutError)", logs.output[0])
        self.assertEqual(sent, [{"type": "text", "token": suspect.BAD_LINE, "last": True}])
        await self.turn(call, "did you hear me")
        self.assertEqual(call.caught, ["keycard"])  # the unheard clue was judged on the next turn

    async def test_slow_first_token_times_out_like_a_failure_and_speech_kept(self):
        sent, model = [], SlowFirstTokenModel()
        call = suspect.Call(collect(sent), model, suspect.Memory(":memory:"), "p")
        with mock.patch.object(suspect, "MODEL_TIMEOUT_S", 0.05), self.assertLogs("suspect", "ERROR") as logs:
            await self.turn(call, "where were you")
        self.assertIn("model call failed: reply (TimeoutError)", logs.output[0])
        self.assertEqual(sent, [{"type": "text", "token": suspect.BAD_LINE, "last": True}])
        await self.turn(call, "hello")
        self.assertEqual(model.history[-1], {"role": "user", "text": "where were you hello"})
        self.assertEqual(marlow_said(sent[1:]), "I was home.")

    async def test_pause_after_first_token_does_not_cut_the_reply(self):
        sent = []
        call = suspect.Call(collect(sent), PausingModel(), suspect.Memory(":memory:"), "p")
        with mock.patch.object(suspect, "MODEL_TIMEOUT_S", 0.05), self.assertNoLogs("suspect", "ERROR"):
            await self.turn(call, "where were you")
        self.assertEqual(marlow_said(sent), "I was home.")


class SlowFirstTokenModel(FakeModel):
    """The first reply's first token never comes in time; later replies are normal."""

    def __init__(self):
        super().__init__()
        self.slow, self.history = True, []

    async def perform(self, system, history):
        self.history = history
        if self.slow:
            self.slow = False
            await asyncio.sleep(10)
        async for token in super().perform(system, history):
            yield token


class PausingModel(FakeModel):
    """Pauses longer than the cap, but only after the first token."""

    async def perform(self, system, history):
        yield "I was "
        await asyncio.sleep(0.2)
        yield "home."


class SlowModel(FakeModel):
    """The judge hangs once, past the timeout."""

    def __init__(self):
        super().__init__()
        self.hung = False

    async def judge(self, speech):
        if not self.hung:
            self.hung = True
            await asyncio.sleep(10)
        return await super().judge(speech)


class FlakyModel(FakeModel):
    """The judge fails once, like a 503 under load."""

    def __init__(self):
        super().__init__()
        self.failed = False

    async def judge(self, speech):
        if not self.failed:
            self.failed = True
            raise RuntimeError("503 high demand")
        return await super().judge(speech)


def told(key):
    return suspect.CLUES[key][2]


def marlow_said(sent):
    return "".join(m["token"] for m in sent if m["type"] == "text" and "lang" not in m)


def sergeant_said(sent):
    return [m["token"] for m in sent if "lang" in m]


def is_marlow_end(message):
    return message["type"] == "text" and message["last"] and "lang" not in message


class DraftModel(FakeModel):
    """Numbers each draft so tests can tell a discarded draft from the one sent."""

    def __init__(self, judge_delay=0.0):
        super().__init__(judge_delay)
        self.drafts = 0

    async def perform(self, system, history):
        self.drafts += 1
        for token in (f"draft{self.drafts} ", "done."):
            yield token
            await asyncio.sleep(0.001)


def collect(sent):
    async def send(message):
        sent.append(message)
    return send


if __name__ == "__main__":
    unittest.main()
