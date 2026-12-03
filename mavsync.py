"""Reads upcoming events from MavSYNC's public RSS feed."""
import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import requests

FEED_URL = "https://mavsync.unomaha.edu/events.rss"
CAMPUS_TZ = ZoneInfo("America/Chicago")
CACHE_SECONDS = 3600
RETRY_SECONDS = 60
EVENT_LINK = re.compile(r"https://mavsync\.unomaha\.edu/event/(\d+)")
# Only an explicit statement in the listing counts as welcoming newcomers.
WELCOME = re.compile(
    r"\b(?:all|everyone|newcomers|beginners) (?:is|are) (?:always )?welcome\b(?! members)"
    r"|\bopen to (?:all students|everyone|anyone|the public)\b"
    r"|\bno (?:previous |prior )?(?:\w+ )?experience (?:is )?(?:required|needed|necessary)\b",
    re.IGNORECASE,
)

_lock = threading.Lock()
_fetch_lock = threading.Lock()
_events = {}
_next_fetch = 0.0
_available = False


def _text(markup):
    markup = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|h\d)>", "\n", markup)
    text = html.unescape(re.sub(r"<[^>]+>", "", markup)).replace("\xa0", " ")
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _description(markup):
    # The feed wraps the description with the title before it and the time and place after it.
    body = markup.split('p-description description">', 1)[-1]
    body = body.rsplit('<time class="dt-start', 1)[0]
    return re.sub(r"\s*\bFrom$", "", _text(body))[:1500]


def parse_feed(xml):
    events = {}
    for item in ET.fromstring(xml).iter("item"):
        link = EVENT_LINK.fullmatch((item.findtext("link") or "").strip())
        name = " ".join((item.findtext("title") or "").split())
        start, end = item.findtext("{events}start"), item.findtext("{events}end")
        if not link or not name or not start or not end:
            continue
        if item.findtext("{events}status") != "confirmed":
            continue
        description = _description(item.findtext("description") or "")
        # The feed's author field holds personal email addresses, so it is never read.
        events[link[1]] = {
            "id": link[1],
            "name": name,
            "host": " ".join((item.findtext("{events}host") or "").split()),
            "start": parsedate_to_datetime(start).astimezone(timezone.utc).isoformat(),
            "end": parsedate_to_datetime(end).astimezone(timezone.utc).isoformat(),
            "location": " ".join((item.findtext("{events}location") or "").split()),
            "categories": [c.text.strip() for c in item.findall("category") if c.text],
            "description": description,
            "newcomers": bool(WELCOME.search(description)),
            "url": link[0],
        }
    return events


def _refresh():
    global _next_fetch, _available
    if time.monotonic() < _next_fetch:
        return
    # One request downloads. Before the first load the others wait for it; after that they keep
    # reading the old events instead of waiting on a slow feed.
    if not _fetch_lock.acquire(blocking=not _available):
        return
    try:
        if time.monotonic() < _next_fetch:
            return
        try:
            response = requests.get(FEED_URL, timeout=15)
            response.raise_for_status()
            fetched = parse_feed(response.content)
        except (requests.RequestException, ET.ParseError, ValueError, TypeError) as error:
            print("MavSYNC feed failed:", error)
            _next_fetch = time.monotonic() + RETRY_SECONDS
            return
        with _lock:
            # Replaced, not merged: an event dropped from the feed may be cancelled.
            _events.clear()
            _events.update(fetched)
            _available = True
        _next_fetch = time.monotonic() + CACHE_SECONDS
    finally:
        _fetch_lock.release()


def starts(event):
    return datetime.fromisoformat(event["start"])


def upcoming():
    """Events that have not started, soonest first, one per recurring series.

    Returns None when the feed has never been reached.
    """
    _refresh()
    with _lock:
        if not _available:
            return None
        events = list(_events.values())
    now = datetime.now(timezone.utc)
    series = {}
    for event in sorted(events, key=lambda e: e["start"]):
        if starts(event) > now:
            series.setdefault((event["name"].lower(), event["host"].lower()), event)
    return list(series.values())


def find(event_id):
    _refresh()
    with _lock:
        return _events.get(event_id)


def when(event):
    local = starts(event).astimezone(CAMPUS_TZ)
    clock = local.strftime("%I:%M %p").lstrip("0")
    days = (local.date() - datetime.now(CAMPUS_TZ).date()).days
    relative = {0: "today, ", 1: "tomorrow, "}.get(days, "")
    return f"{relative}{local:%a %b} {local.day}, {clock}"
