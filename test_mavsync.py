import unittest
from unittest.mock import patch

import main
import mavsync

ITEM = """<item><title>{name}</title><link>{link}</link>
<description><![CDATA[<div class="p-description description">{text}</div>
<div><p>From <time class="dt-start dtstart">x</time></p></div>]]></description>
<category>Social</category><author>someone@unomaha.edu (Club)</author>
<start xmlns="events">Tue, 01 Dec 2099 20:00:00 GMT</start><end xmlns="events">Tue, 01 Dec 2099 21:00:00 GMT</end>
<location xmlns="events">Room 1</location><status xmlns="events">{status}</status><host xmlns="events">Club</host></item>"""


def feed(text="<p>Games &amp; fun</p>", status="confirmed", link="https://mavsync.unomaha.edu/event/5"):
    item = ITEM.format(name="Game Night", link=link, text=text, status=status)
    return mavsync.parse_feed(f"<rss><channel>{item}</channel></rss>")


class FeedTest(unittest.TestCase):
    def test_reads_event_without_author_email(self):
        event = feed()["5"]
        self.assertEqual(event["description"], "Games & fun")
        self.assertEqual(event["start"], "2099-12-01T20:00:00+00:00")
        self.assertNotIn("someone@unomaha.edu", str(event))

    def test_skips_cancelled_and_foreign_links(self):
        self.assertEqual(feed(status="cancelled"), {})
        self.assertEqual(feed(link="https://example.com/event/5"), {})

    def test_newcomers_needs_an_explicit_statement(self):
        self.assertTrue(feed("No previous neuroscience experience is required.")["5"]["newcomers"])
        self.assertTrue(feed("Everyone is welcome!")["5"]["newcomers"])
        self.assertFalse(feed("Meeting for our members.")["5"]["newcomers"])


class AskTest(unittest.TestCase):
    def ask(self, reply, **body):
        event = feed()["5"]
        reply = {"answer": "Hi", "step": "none", "draft": "", "suggestions": [], **reply}
        with patch.object(mavsync, "upcoming", return_value=[event]), \
                patch.object(mavsync, "find", return_value=event), \
                patch.object(main, "chat", return_value=reply):
            return main.ask(main.AskRequest(question="Hello", **body))

    def test_made_up_events_are_dropped(self):
        event = feed()["5"]
        self.assertEqual(main.pick([0, 1, 1, 99, "x", True], [event]), [event])

    def test_chat_replies_never_suggest_events(self):
        self.assertNotIn("picks", self.ask({}))

    def test_matching_events_ranks_by_shared_words(self):
        art = {"name": "Art Club", "host": "", "description": "", "categories": ["Arts"]}
        chess = {**art, "name": "Chess", "categories": []}
        self.assertEqual(main.matching_events("any art events?", [chess, art]), [art])
        self.assertEqual(main.matching_events("what events are there?", [chess, art]), [chess, art])

    def test_matching_events_allows_typos_and_partial_names(self):
        art = {"name": "Art Club", "host": "", "description": "", "categories": ["Arts"]}
        robots = {**art, "name": "Robotics Society", "categories": []}
        chess = {**art, "name": "Chess Night", "categories": []}
        self.assertEqual(main.matching_events("is robot club meeting?", [art, robots], named_only=True), [robots])
        self.assertEqual(main.matching_events("when is chesss night", [art, chess], named_only=True), [chess])
        self.assertEqual(main.matching_events("how do I study better?", [art, robots, chess], named_only=True), [])

    def test_topic_search_does_not_fall_back_to_unrelated_events(self):
        baseball = {"name": "Baseball", "host": "", "description": "Find related content here", "categories": []}
        basketball = {**baseball, "name": "Open Gym", "description": "Play pickup basketball"}
        question = "Can you find basketball related content?"
        self.assertEqual(main.matching_events(question, [baseball, basketball]), [basketball])
        self.assertEqual(main.matching_events(question, [baseball]), [])

    def test_topic_search_reports_no_matches_to_the_model(self):
        event = feed()["5"]
        with patch.object(mavsync, "upcoming", return_value=[event]), \
                patch.object(main, "chat", return_value={"answer": "No matches."}) as chat:
            response = main.ask(main.AskRequest(question="Can you find basketball related content?"))
        self.assertEqual(response["matched_events"], [])
        self.assertIn("No upcoming listings matched this request", chat.call_args.args[0][0]["content"])

    def test_suggestions_are_in_the_students_voice(self):
        self.assertEqual(main.clean_suggestions(["Can I help you?", "Can I go alone?"]), ["Can I go alone?"])

    def test_model_cannot_complete_steps_outside_the_chat(self):
        for step in ("contact", "attend", "learn"):
            self.assertIsNone(self.ask({"step": step, "draft": "Hi"}, event_id="5")["completed"])

    def test_steps_need_an_event_and_a_draft(self):
        self.assertIsNone(self.ask({"step": "expect"})["completed"])
        self.assertIsNone(self.ask({"step": "intro"}, event_id="5")["completed"])
        self.assertEqual(self.ask({"step": "none"}, event_id="5", step="expect")["completed"], "expect")

    def test_open_event_keeps_the_matching_event_list(self):
        event = feed()["5"]
        reply = {"answer": "Hi", "step": "none", "draft": "", "suggestions": []}
        with patch.object(mavsync, "upcoming", return_value=[event]), \
                patch.object(mavsync, "find", return_value=event), \
                patch.object(main, "chat", return_value=reply) as chat:
            main.ask(main.AskRequest(question="What other events are on?", event_id="5"))
        system = chat.call_args[0][0][0]["content"]
        self.assertIn("Matching events from MavSYNC", system)
        self.assertIn("may be asking about this event", system)

    def test_start_falls_back_to_events_and_waits_before_retrying(self):
        event = feed()["5"]
        main.start_cache.clear()
        with patch.object(mavsync, "upcoming", return_value=[event]), \
                patch.object(main, "make_start", side_effect=main.HTTPException(502)) as make_start:
            first, second = main.start(), main.start()
        main.start_cache.clear()
        self.assertIsNone(first["greeting"])
        self.assertEqual(first["soonest"], [event])
        self.assertEqual(second["soonest"], [event])
        self.assertEqual(make_start.call_count, 1)

    def test_opening_an_event_never_completes_another_step(self):
        answer = self.ask({"step": "intro", "draft": "Hi"}, event_id="5", step="learn")
        self.assertIsNone(answer["completed"])
        self.assertEqual(answer["draft"], "")


if __name__ == "__main__":
    unittest.main()
