import json
import unittest

from demo.agent.agent_loop import _parse_tool_call


class ToolCallParsingTest(unittest.TestCase):
    def test_preserves_closing_braces_inside_answer(self):
        call = {"name": "answer", "parameters": {"answer": "The text reads }}}."}}
        self.assertEqual(_parse_tool_call(f"<tool>{json.dumps(call)}</tool>"), call)

    def test_preserves_nested_json(self):
        call = {"name": "answer", "parameters": {"metadata": {"value": 1}}}
        self.assertEqual(_parse_tool_call(f"<tool>{json.dumps(call)}</tool>"), call)

    def test_recovers_one_extra_trailing_brace(self):
        call = {"name": "answer", "parameters": {"answer": "The text reads }}}."}}
        self.assertEqual(_parse_tool_call("<tool>" + json.dumps(call) + "}</tool>"), call)

    def test_rejects_invalid_json(self):
        for raw in ("not json", "[]", "{}{}", "{}}}", "null}"):
            with self.subTest(raw=raw):
                self.assertIsNone(_parse_tool_call(f"<tool>{raw}</tool>"))


if __name__ == "__main__":
    unittest.main()
