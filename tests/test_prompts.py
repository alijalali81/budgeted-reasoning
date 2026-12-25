import unittest

from budgeted_reasoning.generation import completion_from_ids
from budgeted_reasoning.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_messages,
    format_prompt,
)


class FakeTokenizer:
    def __init__(self, accept_thinking: bool = True) -> None:
        self.accept_thinking = accept_thinking
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if "enable_thinking" in kwargs and not self.accept_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        thinking = kwargs.get("enable_thinking", "<not-passed>")
        return f"PROMPT[{thinking}]:" + messages[-1]["content"]


class PromptTests(unittest.TestCase):
    def test_messages_contain_system_and_question(self) -> None:
        messages = build_messages("What is 2+2?")
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
        self.assertIn("What is 2+2?", messages[1]["content"])
        self.assertIn("\\boxed{}", SYSTEM_PROMPT)
        self.assertEqual(PROMPT_VERSION, "math-cot-boxed-v1")

    def test_format_prompt_passes_thinking_flag(self) -> None:
        tokenizer = FakeTokenizer(accept_thinking=True)
        prompt = format_prompt(tokenizer, "Q?", enable_thinking=False)
        self.assertEqual(prompt, "PROMPT[False]:Problem:\nQ?")
        self.assertTrue(tokenizer.calls[0][1]["add_generation_prompt"])
        self.assertFalse(tokenizer.calls[0][1]["tokenize"])

    def test_format_prompt_falls_back_without_thinking_support(self) -> None:
        tokenizer = FakeTokenizer(accept_thinking=False)
        prompt = format_prompt(tokenizer, "Q?", enable_thinking=True)
        self.assertEqual(prompt, "PROMPT[<not-passed>]:Problem:\nQ?")
        self.assertEqual(len(tokenizer.calls), 2)


class CompletionTruncationTests(unittest.TestCase):
    def test_eos_stop_counts_eos_token(self) -> None:
        content, tokens, reason = completion_from_ids([10, 11, 99, 77, 77], {99}, {0})
        self.assertEqual(content, [10, 11])
        self.assertEqual(tokens, 3)
        self.assertEqual(reason, "stop")

    def test_pad_stop_does_not_count_pad(self) -> None:
        content, tokens, reason = completion_from_ids([10, 11, 0, 0], {99}, {0})
        self.assertEqual(content, [10, 11])
        self.assertEqual(tokens, 2)
        self.assertEqual(reason, "stop")

    def test_length_stop(self) -> None:
        content, tokens, reason = completion_from_ids([10, 11, 12], {99}, {0})
        self.assertEqual(content, [10, 11, 12])
        self.assertEqual(tokens, 3)
        self.assertEqual(reason, "length")

    def test_eos_takes_priority_when_same_as_pad(self) -> None:
        content, tokens, reason = completion_from_ids([10, 99, 99], {99}, {99})
        self.assertEqual(content, [10])
        self.assertEqual(tokens, 2)
        self.assertEqual(reason, "stop")

    def test_empty_generation(self) -> None:
        self.assertEqual(completion_from_ids([], {99}, {0}), ([], 0, "length"))


if __name__ == "__main__":
    unittest.main()
