import unittest

from decision import (
    ChatDecision,
    DecisionPolicy,
    choose_action,
    format_transcript,
    is_image_followup_question,
    parse_classifier_response,
)


class ParseClassifierResponseTests(unittest.TestCase):
    def test_parses_fenced_json(self):
        decision = parse_classifier_response(
            """```json
            {"target":"bot","action":"reply","confidence":0.91,
             "reason":"引用了机器人","needs_search":true,"search_query":"这个这个 梗"}
            ```"""
        )
        self.assertEqual(decision.target, "bot")
        self.assertEqual(decision.action, "reply")
        self.assertAlmostEqual(decision.confidence, 0.91)
        self.assertTrue(decision.needs_search)
        self.assertEqual(decision.search_query, "这个这个 梗")

    def test_fails_closed_on_invalid_json(self):
        decision = parse_classifier_response("当然应该回复呀")
        self.assertEqual(decision.action, "ignore")
        self.assertEqual(decision.confidence, 0.0)

    def test_rejects_reply_to_another_member(self):
        decision = parse_classifier_response(
            '{"target":"member","action":"reply","confidence":0.99}'
        )
        self.assertEqual(decision.action, "ignore")

    def test_clamps_confidence(self):
        decision = parse_classifier_response(
            '{"target":"bot","action":"reply","confidence":9}'
        )
        self.assertEqual(decision.confidence, 1.0)


class ChooseActionTests(unittest.TestCase):
    def setUp(self):
        self.policy = DecisionPolicy()

    def test_direct_bot_message_replies(self):
        result = choose_action(
            ChatDecision(target="bot", action="reply", confidence=0.9),
            self.policy,
            seconds_since_bot_reply=100,
            seconds_since_interjection=100,
            probability_roll=0.99,
        )
        self.assertTrue(result.should_respond)
        self.assertEqual(result.mode, "reply")

    def test_direct_signal_uses_guarded_lower_threshold(self):
        result = choose_action(
            ChatDecision(target="bot", action="reply", confidence=0.56),
            self.policy,
            seconds_since_bot_reply=100,
            seconds_since_interjection=100,
            probability_roll=0.99,
            direct_signal=True,
        )
        self.assertTrue(result.should_respond)

    def test_reply_cooldown_prevents_burst(self):
        result = choose_action(
            ChatDecision(target="bot", action="reply", confidence=0.99),
            self.policy,
            seconds_since_bot_reply=0.5,
            seconds_since_interjection=100,
            probability_roll=0.0,
        )
        self.assertFalse(result.should_respond)

    def test_interjection_requires_probability_gate(self):
        decision = ChatDecision(target="group", action="interject", confidence=0.95)
        blocked = choose_action(
            decision,
            self.policy,
            seconds_since_bot_reply=100,
            seconds_since_interjection=100,
            probability_roll=0.8,
        )
        allowed = choose_action(
            decision,
            self.policy,
            seconds_since_bot_reply=100,
            seconds_since_interjection=100,
            probability_roll=0.1,
        )
        self.assertFalse(blocked.should_respond)
        self.assertTrue(allowed.should_respond)
        self.assertEqual(allowed.mode, "interject")


class TranscriptTests(unittest.TestCase):
    def test_keeps_recent_text_when_truncated(self):
        transcript = format_transcript(["a" * 80, "LATEST"], max_chars=30)
        self.assertIn("LATEST", transcript)
        self.assertTrue(transcript.startswith("[较早消息已省略]"))


class ImageFollowupTests(unittest.TestCase):
    def test_recognizes_short_image_questions(self):
        for text in ("这啥", "这是啥啊？", "啥意思", "这什么意思", "有人懂吗"):
            with self.subTest(text=text):
                self.assertTrue(is_image_followup_question(text))

    def test_does_not_match_unrelated_chat(self):
        for text in ("这啥时候发售", "有人懂 Python 吗", "我不知道什么意思"):
            with self.subTest(text=text):
                self.assertFalse(is_image_followup_question(text))


if __name__ == "__main__":
    unittest.main()
