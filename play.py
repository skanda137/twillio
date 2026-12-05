"""Interrogate Marlow by typing. Needs only GEMINI_API_KEY, no Twilio."""
import asyncio
import logging
import os

import suspect


async def show(message: dict) -> None:
    print(message["token"], end="\n" if message["last"] else "", flush=True)


async def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("suspect").setLevel(logging.INFO)
    call = suspect.Call(show, suspect.Gemini(os.environ["GEMINI_API_KEY"]),
                        suspect.Memory(":memory:"), "text-player")
    print(suspect.briefing(call.caught))
    while len(call.caught) < len(suspect.CLUES) and call.turns < suspect.MAX_TURNS_PER_CALL:
        await call.on_prompt(input("\nYou: "))
        await call.reply


if __name__ == "__main__":
    asyncio.run(main())
