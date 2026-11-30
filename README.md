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

LIBERA uses a curated resource list. It does not browse MavSYNC live or verify event details in real time.

## Run locally

With the Python virtual environment active, the project dependencies installed, and the configured Ollama server running, start the backend from the project directory:

```bash
OLLAMA_MODEL="model_name" python -m uvicorn main:app --host 0.0.0.0 --port 8000
