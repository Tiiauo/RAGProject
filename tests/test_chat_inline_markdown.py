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


class ChatAvatarTest(TestCase):
    def test_user_and_bot_avatars_share_centered_glyph_styling(self):
        root = Path(__file__).parents[1]
        page = (root / "rag_engine/web/page/chat.html").read_text(encoding="utf-8")
        style = (root / "rag_engine/web/page/book-theme.css").read_text(encoding="utf-8")

        self.assertNotIn('class="avatar bot">阅', page)
        self.assertNotIn('class="avatar bot">🤖', page)
        self.assertIn('content: "我";', style)
        self.assertIn('content: "書";', style)
        self.assertIn("font-size: 16px;", style)
        self.assertIn("transform: translateY(4px);", style)


class TopNavigationStyleTest(TestCase):
    def test_navigation_has_readable_type_and_clear_active_state(self):
        style = (Path(__file__).parents[1] / "rag_engine/web/page/book-theme.css").read_text(encoding="utf-8")

        self.assertIn("font-size: 14px;", style)
        self.assertIn("height: 3px;", style)
        self.assertIn(".top-nav .active", style)
        self.assertIn("font-weight: 800;", style)
