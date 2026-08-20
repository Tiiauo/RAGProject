from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rag_engine.web.api import retrieval_service


class ConversationTitleTest(TestCase):
    def test_generate_title_from_latest_ten_messages(self):
        repo = Mock()
        # 仓储返回最新消息优先；标题提示词必须恢复为自然阅读顺序。
        repo.get_recent_history.return_value = [
            {"role": "assistant", "text": "叶文洁影响了人类文明。"},
            {"role": "user", "text": "介绍三体中的叶文洁。"},
        ]
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content="会话标题： 三体叶文洁人物解析")

        with (
            patch.object(retrieval_service, "get_chat_history_repository", return_value=repo),
            patch.object(retrieval_service, "init_chat_model", return_value=model),
        ):
            title = retrieval_service.generate_conversation_title("session-1")

        self.assertEqual(title, "三体叶文洁人物解析")
        repo.get_recent_history.assert_called_once_with("session-1", limit=10)
        prompt = model.invoke.call_args.args[0][1]["content"]
        self.assertLess(prompt.index("user: 介绍三体中的叶文洁。"), prompt.index("assistant: 叶文洁影响了人类文明。"))

    def test_normalize_title_limits_model_output(self):
        self.assertEqual(
            retrieval_service._normalize_conversation_title("标题：" + "长" * 20 + "\n这是额外解释"),
            "长" * 18 + "…",
        )
