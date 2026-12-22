"""Interrogate Marlow by typing. Needs only GEMINI_API_KEY, no Twilio."""
import asyncio
import logging
import os

import suspect


async def show(message: dict) -> None:
    if "lang" in message:  # the sergeant's reply
        print(f"\nSergeant: {message['token']}", flush=True)
    else:
        print(message["token"], end="\n" if message["last"] else "", flush=True)


async def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("suspect").setLevel(logging.INFO)
    call = suspect.Call(show, suspect.Gemini(os.environ["GEMINI_API_KEY"]),
                        suspect.Memory(":memory:"), "text-player")
    print(f"Marlow: {suspect.greeting(call.returning)}")
    while call.turns < suspect.MAX_TURNS_PER_CALL:
        await call.on_prompt(input("\nYou: "))
        print("Marlow: ", end="", flush=True)
        await call.reply
        if len(call.caught) == len(suspect.CLUES):
            break


if __name__ == "__main__":
    asyncio.run(main())
