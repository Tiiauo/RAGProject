from pathlib import Path
from unittest import TestCase


class ChatInlineMarkdownTest(TestCase):
    def test_bold_uses_safe_dom_nodes(self):
        page = (Path(__file__).parents[1] / "rag_engine/web/page/chat.html").read_text(encoding="utf-8")

        self.assertIn("function renderInlineBold", page)
        self.assertIn("document.createElement('strong')", page)
        self.assertIn("document.createTextNode", page)
        self.assertNotIn("textEl.innerHTML = text", page)
