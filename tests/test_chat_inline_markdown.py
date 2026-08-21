from pathlib import Path
from unittest import TestCase


class ChatInlineMarkdownTest(TestCase):
    def test_bold_uses_safe_dom_nodes(self):
        page = (Path(__file__).parents[1] / "rag_engine/web/page/chat.html").read_text(encoding="utf-8")

        self.assertIn("function renderInlineBold", page)
        self.assertIn("document.createElement('strong')", page)
        self.assertIn("document.createTextNode", page)
        self.assertNotIn("textEl.innerHTML = text", page)


class ChatConversationDeleteTest(TestCase):
    def test_delete_reuses_history_endpoint_and_keeps_a_fallback_conversation(self):
        page = (Path(__file__).parents[1] / "rag_engine/web/page/chat.html").read_text(encoding="utf-8")

        self.assertIn("/history/${targetSessionId}", page)
        self.assertIn("method: 'DELETE'", page)
        self.assertIn("conversations = conversations.filter", page)
        self.assertIn("conversations.push({id: createSessionId()", page)


class ChatAutoScrollTest(TestCase):
    def test_stream_only_follows_when_reader_is_near_bottom(self):
        page = (Path(__file__).parents[1] / "rag_engine/web/page/chat.html").read_text(encoding="utf-8")

        self.assertIn("function isChatNearBottom()", page)
        self.assertIn("const shouldFollow = isChatNearBottom();", page)
        self.assertIn("if (shouldFollow) scrollToBottom();", page)
