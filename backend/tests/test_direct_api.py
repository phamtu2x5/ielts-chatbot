import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app import main
from app.config import AppSettings
from app.llm import (
    DirectSourceDecision,
    UserFactExtractionDecision,
    direct_answer_instructions,
)
from app.session_store import SessionStore


class SessionStoreTests(unittest.TestCase):
    def test_sessions_are_isolated_and_deleted_independently(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(
                Path(temp_dir),
                grace_ttl_seconds=5,
                hard_ttl_seconds=30,
            )
            first = uuid4()
            second = uuid4()
            store.begin_operation(first)
            store.write_memory(first, [{"role": "user", "content": "one"}], {})
            store.end_operation(first)
            store.begin_operation(second)
            store.write_memory(second, [{"role": "user", "content": "two"}], {})
            store.end_operation(second)

            self.assertEqual(store.read_memory(first)["messages"][0]["content"], "one")
            self.assertEqual(store.read_memory(second)["messages"][0]["content"], "two")
            self.assertTrue(store.delete(first))
            self.assertEqual(store.read_memory(first)["messages"], [])
            self.assertEqual(store.read_memory(second)["messages"][0]["content"], "two")

    def test_active_session_deletion_waits_for_operation_to_finish(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(Path(temp_dir), 5, 30)
            session_id = uuid4()
            store.begin_operation(session_id)
            self.assertTrue(store.delete(session_id))
            self.assertTrue((Path(temp_dir) / str(session_id)).exists())
            self.assertTrue(store.end_operation(session_id))
            self.assertFalse((Path(temp_dir) / str(session_id)).exists())


class DirectApiTests(unittest.TestCase):
    def test_direct_branch_exposes_only_production_routes(self) -> None:
        paths = {route.path for route in main.app.routes}
        self.assertIn("/chat/stream", paths)
        self.assertIn("/health", paths)
        self.assertIn("/ready", paths)
        self.assertIn("/warmup", paths)
        self.assertIn("/sessions/{session_id}", paths)
        self.assertNotIn("/documents/upload", paths)
        self.assertNotIn("/search", paths)

    def test_chat_stream_persists_backend_owned_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(Path(temp_dir), 5, 30)
            session_id = uuid4()
            no_facts = UserFactExtractionDecision(
                facts=(),
                attempted=False,
                attempts=0,
                duration_seconds=0.0,
                raw_output_preview="",
            )
            with (
                patch.object(main, "get_session_store", return_value=store),
                patch.object(main, "extract_user_facts", AsyncMock(return_value=no_facts)),
                patch.object(
                    main,
                    "generate_direct_answer",
                    AsyncMock(return_value=("Xin chào!", {})),
                ),
                TestClient(main.app) as client,
            ):
                headers = {}
                if main.settings.api_auth_required:
                    headers["Authorization"] = f"Bearer {main.settings.api_auth_token}"
                response = client.post(
                    "/chat/stream",
                    json={"session_id": str(session_id), "message": "xin chào"},
                    headers=headers,
                )

            self.assertEqual(response.status_code, 200)
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual(events[-1]["type"], "done")
            self.assertEqual(
                "".join(event.get("token", "") for event in events),
                "Xin chào!",
            )
            memory = store.read_memory(session_id)
            self.assertEqual([item["role"] for item in memory["messages"]], ["user", "assistant"])


class ReadinessApiTests(unittest.TestCase):
    def setUp(self) -> None:
        main._OLLAMA_READINESS_CACHE = None
        main._OLLAMA_READINESS_CACHE_EXPIRES_AT = 0.0

    def _get_ready(self, ollama: dict[str, object]):
        with (
            patch.object(
                main,
                "_check_ollama_readiness",
                AsyncMock(return_value=ollama),
            ),
            patch.object(main, "OLLAMA_READINESS_CACHE_TTL_SECONDS", 0.0),
            TestClient(main.app) as client,
        ):
            return client.get("/ready")

    def test_ready_when_ollama_has_configured_model(self) -> None:
        response = self._get_ready(
            {
                "reachable": True,
                "model_available": True,
                "model_resident": False,
                "reason": None,
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ready")
        self.assertFalse(response.json()["model"]["resident"])

    def test_unavailable_when_ollama_cannot_be_reached(self) -> None:
        response = self._get_ready(
            {
                "reachable": False,
                "model_available": False,
                "model_resident": None,
                "reason": "ollama_unreachable",
            }
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["reason"], "ollama_unreachable")

    def test_unavailable_when_configured_model_is_missing(self) -> None:
        response = self._get_ready(
            {
                "reachable": True,
                "model_available": False,
                "model_resident": False,
                "reason": "model_missing",
            }
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["ollama"], "ok")
        self.assertEqual(response.json()["reason"], "model_missing")


class DirectGenerationTests(unittest.IsolatedAsyncioTestCase):
    async def test_simple_direct_answer_uses_chat_without_retry(self) -> None:
        request = main.ChatRequest(session_id=uuid4(), message="xin chào")
        with patch.object(
            main,
            "query_ollama_chat",
            AsyncMock(return_value="Xin chào! Mình có thể giúp gì cho bạn?"),
        ) as chat:
            answer, _ = await main.generate_direct_answer(request)

        self.assertEqual(answer, "Xin chào! Mình có thể giúp gì cho bạn?")
        self.assertEqual(chat.await_count, 1)

    async def test_writing_contract_retries_once_and_selects_valid_length(self) -> None:
        request = main.ChatRequest(
            session_id=uuid4(),
            message=(
                "Hãy viết một đoạn văn khoảng 150 từ bằng tiếng Anh về lợi ích "
                "của giáo dục trực tuyến."
            ),
        )
        source = DirectSourceDecision(
            source="available",
            attempts=1,
            duration_seconds=0.01,
            raw_output_preview='{"source":"available"}',
        )
        short = "Online learning helps students." * 10
        valid = " ".join(["Learning"] * 150) + "."
        with (
            patch.object(main, "classify_direct_source", AsyncMock(return_value=source)),
            patch.object(
                main,
                "query_ollama_chat",
                AsyncMock(side_effect=[short, valid]),
            ) as chat,
        ):
            answer, _ = await main.generate_direct_answer(request)

        self.assertEqual(answer, valid)
        self.assertEqual(chat.await_count, 2)

    async def test_false_language_refusal_triggers_retry_and_recovery(self) -> None:
        request = main.ChatRequest(
            session_id=uuid4(),
            message=(
                "Trả lời hoàn toàn bằng tiếng Anh: Explain three common mistakes "
                "Vietnamese learners make in IELTS Writing Task 2."
            ),
        )
        false_refusal = (
            "I'm sorry, but I can only respond in English when you specifically ask for it."
        )
        valid_answer = (
            "Three common mistakes include weak thesis statements, informal vocabulary, "
            "and subject-verb agreement errors."
        )
        with patch.object(
            main,
            "query_ollama_chat",
            AsyncMock(side_effect=[false_refusal, valid_answer]),
        ) as chat:
            answer, _ = await main.generate_direct_answer(request)

        self.assertEqual(answer, valid_answer)
        self.assertEqual(chat.await_count, 2)

    def test_runtime_defaults_and_exam_facts_prompt(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            defaults = AppSettings()
        self.assertEqual(defaults.ollama_direct_temperature, 0.15)
        self.assertEqual(defaults.chat_max_concurrency, 4)

        instructions = "\n".join(direct_answer_instructions())
        self.assertIn("Task Response", instructions)
        self.assertIn("Reading 60 minutes (40 questions", instructions)


if __name__ == "__main__":
    unittest.main()
