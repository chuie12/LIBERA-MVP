# LIBERA-MVP

LIBERA is an AI-assisted web app that helps University of Nebraska at Omaha (UNO) students find campus resources and take a first step toward using them. Students can ask questions in everyday language and get a short explanation, an official link when available, and a practical next step.

## What LIBERA does

- Helps students find UNO resources such as Career Services, the Writing Center, and MavSYNC.
- Uses follow-up questions to understand what a student needs and offer a next step that fits their situation.
- Helps students explore campus involvement at their own pace. For example, if weekly meetings are hard to fit in, LIBERA can suggest looking for a one-time event on MavSYNC.
- Offers to help draft a message when a student wants to ask an organization what to expect or whether visitors can attend.

The participation guidance draws on feedback from UNO’s Office of Student Leadership and Involvement. LIBERA directs students to MavSYNC or the organization’s contact for current event details, registration requirements, and membership expectations.

## How it works

The web interface sends questions to a FastAPI backend. The backend uses the campus resources in `resources.json` and matches student questions against trigger phrases in `motivation.json` to supply relevant guidance. Ollama generates the chat response using that context.

Upcoming events come from MavSYNC's public RSS feed (`mavsync.py`), refreshed hourly. The model picks events to suggest when a chat starts, and the server only shows events that are in the feed. During the chat it names matching events only when asked. Cancelled events are left out, and organizers' email addresses in the feed are not read. LIBERA does not verify that a listing is correct.

Levels, XP values, and the first steps for an event are set in `progress.json`. The greeting, daily quest, picks, and suggested messages are written by the model once a day. XP and event steps are stored only in the student's browser.

## Run locally

With the Python virtual environment active, the project dependencies installed, and the configured Ollama server running, start the backend from the project directory:

```bash
OLLAMA_URL="http://localhost:11434" OLLAMA_MODEL="model_name" python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Optional settings: `OLLAMA_THINK` (`true` or `false`) and `OLLAMA_NUM_CTX` (default `16384`; the event list needs about 8,000 or more).

Run the tests with `python -m unittest`.
