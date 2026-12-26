import unittest
from unittest.mock import patch

from PIL import Image

from demo.agent.vlm_client import VLMClient


class MessagePreparationTest(unittest.TestCase):
    def test_preserves_tool_call_and_result_ids(self):
        messages = [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
        ]
        client = VLMClient.__new__(VLMClient)
        self.assertEqual(client._prepare_messages(messages), messages)

    def test_image_conversion_preserves_name_and_original_content(self):
        image = Image.new("RGB", (2, 2))
        content = [{"type": "pil_image", "image": image}]
        client = VLMClient.__new__(VLMClient)
        client.max_image_side = 512
        message = {"role": "user", "name": "reader", "content": content}
        with patch("demo.agent.vlm_client.pil_to_base64_url", return_value="data:example"):
            result = client._prepare_messages([message])[0]
        self.assertEqual(result["name"], "reader")
        self.assertEqual(result["content"][0]["image_url"]["url"], "data:example")
        self.assertIs(message["content"][0]["image"], image)
