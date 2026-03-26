"""Unit tests for sglang.srt.managers.template_manager — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu-only")

import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.managers.template_manager import TemplateManager


class TestTemplateManagerInit(unittest.TestCase):
    """Verify default state after construction."""

    def test_defaults(self):
        tm = TemplateManager()
        self.assertIsNone(tm.chat_template_name)
        self.assertIsNone(tm.completion_template_name)
        self.assertEqual(tm.jinja_template_content_format, "openai")
        self.assertFalse(tm.force_reasoning)


class TestDetectReasoningPattern(unittest.TestCase):
    """Test _detect_reasoning_pattern with various template strings."""

    def setUp(self):
        self.tm = TemplateManager()

    def test_none_template_returns_false(self):
        self.assertFalse(self.tm._detect_reasoning_pattern(None))

    def test_empty_template_returns_false(self):
        self.assertFalse(self.tm._detect_reasoning_pattern(""))

    def test_template_without_think_tag_returns_false(self):
        template = "{{ messages }}"
        self.assertFalse(self.tm._detect_reasoning_pattern(template))

    def test_template_with_think_tag_returns_true(self):
        template = r"<|im_start|>assistant\n<think>\n"
        self.assertTrue(self.tm._detect_reasoning_pattern(template))

    def test_template_with_partial_pattern_returns_false(self):
        # Only <think> without the full pattern
        template = "<think>some reasoning</think>"
        self.assertFalse(self.tm._detect_reasoning_pattern(template))


class TestGuessChatTemplateFromModelPath(unittest.TestCase):
    """Test template inference from model path."""

    def setUp(self):
        self.tm = TemplateManager()

    @patch("sglang.srt.managers.template_manager.get_conv_template_by_model_path")
    def test_known_model_sets_template(self, mock_get):
        mock_get.return_value = "chatml"
        self.tm.guess_chat_template_from_model_path("/models/Qwen-7B")
        self.assertEqual(self.tm.chat_template_name, "chatml")

    @patch("sglang.srt.managers.template_manager.get_conv_template_by_model_path")
    def test_unknown_model_leaves_none(self, mock_get):
        mock_get.return_value = None
        self.tm.guess_chat_template_from_model_path("/models/unknown-model")
        self.assertIsNone(self.tm.chat_template_name)


class TestSelectNamedTemplate(unittest.TestCase):
    """Test _select_named_template for dict-based HF templates."""

    def setUp(self):
        self.tm = TemplateManager()

    def test_empty_dict_raises(self):
        mock_tm = MagicMock()
        with self.assertRaises(ValueError):
            self.tm._select_named_template({}, mock_tm)

    def test_single_template_selects_first(self):
        mock_tm = MagicMock()
        mock_tm.server_args.hf_chat_template_name = None
        templates = {"default": "template_content"}
        result = self.tm._select_named_template(templates, mock_tm)
        self.assertEqual(result, "template_content")

    def test_preferred_name_selects_correct(self):
        mock_tm = MagicMock()
        mock_tm.server_args.hf_chat_template_name = "tool_use"
        templates = {
            "default": "default_content",
            "tool_use": "tool_use_content",
        }
        result = self.tm._select_named_template(templates, mock_tm)
        self.assertEqual(result, "tool_use_content")

    def test_preferred_name_not_found_raises(self):
        mock_tm = MagicMock()
        mock_tm.server_args.hf_chat_template_name = "nonexistent"
        templates = {"default": "content"}
        with self.assertRaises(ValueError) as ctx:
            self.tm._select_named_template(templates, mock_tm)
        self.assertIn("nonexistent", str(ctx.exception))

    def test_no_preferred_selects_first_of_multiple(self):
        mock_tm = MagicMock()
        mock_tm.server_args.hf_chat_template_name = None
        templates = {"alpha": "a_content", "beta": "b_content"}
        result = self.tm._select_named_template(templates, mock_tm)
        self.assertEqual(result, "a_content")


class TestLoadExplicitChatTemplate(unittest.TestCase):
    """Test _load_explicit_chat_template error handling."""

    def setUp(self):
        self.tm = TemplateManager()

    @patch("sglang.srt.managers.template_manager.chat_template_exists")
    @patch("os.path.exists")
    def test_invalid_name_and_path_raises(self, mock_exists, mock_template_exists):
        mock_template_exists.return_value = False
        mock_exists.return_value = False
        mock_tm = MagicMock()
        with self.assertRaises(RuntimeError) as ctx:
            self.tm._load_explicit_chat_template(mock_tm, "invalid_template")
        self.assertIn("invalid_template", str(ctx.exception))

    @patch("sglang.srt.managers.template_manager.chat_template_exists")
    def test_builtin_name_sets_template(self, mock_template_exists):
        mock_template_exists.return_value = True
        mock_tm = MagicMock()
        self.tm._load_explicit_chat_template(mock_tm, "chatml")
        self.assertEqual(self.tm.chat_template_name, "chatml")


if __name__ == "__main__":
    unittest.main()
