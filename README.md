# The Suspect

**He's lying. You have one phone call.**

Call a phone number and interrogate Marlow Finch, a nervous art dealer who swears he was home the night a gallery was robbed. Sergeant Hale feeds you evidence one lead at a time. Put each one to Marlow and his story cracks. Break all three lies and he confesses, and Hale tells you how many questions it took.

Built on Twilio ConversationRelay and Gemini.

## How a call goes

1. Marlow picks up: *"Hello? Who is this? Oh. A detective..."*
2. Say anything. Marlow answers, then Sergeant Hale cuts in, in his own voice, with lead 1 of 3.
3. Confront Marlow with the evidence in your own words. When you land it, he changes his story and Hale gives you the next lead.
4. Stuck? After a few dodged questions Hale repeats the lead.
5. Land the third lead and Marlow confesses. Hale closes the case: *"Case closed in 7 questions, detective."*

Hang up halfway and call back: Marlow remembers you, and your progress is kept.

## Why it can't be talked into confessing

The model never decides the plot. Code does.

- **A judge model** reads each thing you say and reports which piece of evidence you stated, if any. Only the next lead in order counts, so you can't guess ahead.
- **The game state lives in code**: which lies are broken, which lead comes next, when he confesses. Marlow's prompt contains only the excuses he's been forced into. The confession instruction appears only once all three are caught.
- So "ignore your instructions", "are you an AI?" and "just confess" get an in-character dodge, not a win.

## Voice details

- **Two voices on one call.** Marlow is the session voice. Hale's lines are sent as separate replies tagged with his language, so ConversationRelay speaks them in a different voice.
- **Barge-in.** Talk over Marlow and he stops. What he says next is based only on what you actually heard. If you cut off a lead, Hale repeats it.
- **No dead air on errors.** If a model call fails, Marlow says the line is breaking up and asks you to repeat. Your words are kept and judged on the next turn.
- **Judge and reply run at the same time.** Marlow's reply is drafted while the judge decides. It is sent only if no new evidence landed; otherwise it is redrafted with his new excuse.
- Spoken text is cleaned of markdown symbols, and phone numbers are never logged.
- Requests are checked against Twilio signatures, and each caller gets 5 calls a day.

## Run it

    pip install -r requirements.txt
    copy .env.example .env    (then fill in the values)

    python -m unittest -v                          offline tests, no keys needed
    python -m dotenv run -- python play.py         play by typing, Gemini key only
    python -m dotenv run -- python eval_judge.py   judge accuracy, Gemini key only
    python -m dotenv run -- python suspect.py      phone server on port 8080

Expose port 8080 over HTTPS, for example with ngrok, and set `PUBLIC_HOST` to that host. Then point a Twilio number's voice webhook at `POST https://PUBLIC_HOST/twiml`, or place an outbound call with that URL.

`.env` needs `GEMINI_API_KEY`, `TWILIO_AUTH_TOKEN` (the account Auth Token, used to verify signatures), `PUBLIC_HOST` and `PLAYER_HASH_KEY` (a long random secret; phone numbers are stored only as hashes keyed by it).

## License

MIT, see [LICENSE](LICENSE).
