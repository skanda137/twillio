# The Suspect

A phone interrogation game built on Twilio ConversationRelay and Gemini. You are the detective; Marlow Finch is lying.

## Setup
    pip install -r requirements.txt
    copy .env.example .env    (then fill in the values)

## Run
    python -m unittest -v                          offline tests, no keys
    python -m dotenv run -- python play.py         text game, Gemini key only
    python -m dotenv run -- python eval_judge.py   judge accuracy, Gemini key only
    python -m dotenv run -- python suspect.py      phone server (run `ngrok http 8080` first)

Point a Twilio call at `https://PUBLIC_HOST/twiml`.
