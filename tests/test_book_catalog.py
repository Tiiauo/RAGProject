import json
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import MagicMock, Mock, patch

from rag_engine.ingestion.nodes import node_item_name_recognition
from rag_engine.infrastructure.mongo_client_tool import BookRepository
from rag_engine.web.api import retrieval_service


class BookRepositoryListTest(TestCase):
    def test_list_books_uses_projection_sort_and_pagination(self):
        collection = Mock()
        cursor = MagicMock()
        cursor.__iter__.return_value = iter([{"book_id": "book-1"}])
        collection.find.return_value.sort.return_value.skip.return_value.limit.return_value = cursor
        collection.count_documents.return_value = 7
        repository = BookRepository.__new__(BookRepository)
        repository.collection = collection

        items, total = repository.list_books(page=2, page_size=6)

        self.assertEqual(items, [{"book_id": "book-1"}])
        self.assertEqual(total, 7)
        collection.find.return_value.sort.return_value.skip.assert_called_once_with(6)
        collection.find.return_value.sort.return_value.skip.return_value.limit.assert_called_once_with(6)
        projection = collection.find.call_args.args[1]
        self.assertNotIn("documents", projection)


class BookCatalogApiTest(IsolatedAsyncioTestCase):
    async def test_catalog_response_and_missing_publisher(self):
        repository = Mock()
        repository.list_books.return_value = ([{
            "book_id": "book-1",
            "book_title": "三体",
            "authors": ["刘慈欣"],
        }], 7)

        with patch.object(retrieval_service, "get_book_repository", return_value=repository):
            result = await retrieval_service.get_books(page=1, page_size=6)

        self.assertEqual(result["items"][0]["publisher"], "-")
        self.assertEqual(result["total_pages"], 2)
        repository.list_books.assert_called_once_with(1, 6)


class BookCatalogPageTest(TestCase):
    def test_page_uses_catalog_api_and_safe_empty_fallbacks(self):
        page = (Path(__file__).parents[1] / "rag_engine/web/page/books.html").read_text(encoding="utf-8")

        self.assertIn("/books?page=${page}&page_size=${PAGE_SIZE}", page)
        self.assertIn("book.publisher || '-'", page)
        self.assertIn("if (!timestamp) return '-'", page)


class PublisherIngestionTest(TestCase):
    def test_recognized_publisher_is_written_to_books(self):
        collection = Mock()
        collection.find_one.return_value = None
        repository = BookRepository.__new__(BookRepository)
        repository.collection = collection
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content=json.dumps({
            "book_title": "三体",
            "authors": ["刘慈欣"],
            "isbn": "",
            "publisher": "重庆出版社",
            "publication_date": "",
            "categories": ["科幻"],
            "tags": [],
            "summary": "",
            "content_type": "book_content",
        }, ensure_ascii=False))
        node = node_item_name_recognition.NodeItemNameRecognition()

        with (
            patch.object(node_item_name_recognition, "init_chat_model", return_value=model),
            patch.object(node_item_name_recognition, "get_book_repository", return_value=repository),
            patch.object(node, "_upsert_title_index"),
        ):
            result = node.process({
                "task_id": "task-1",
                "file_title": "三体.md",
                "chunks": [{"content": "出版：重庆出版社", "source_filename": "三体.md"}],
            })

        first_update = collection.update_one.call_args_list[0]
        self.assertEqual(first_update.args[1]["$set"]["publisher"], "重庆出版社")
        self.assertEqual(result["publisher"], "重庆出版社")
