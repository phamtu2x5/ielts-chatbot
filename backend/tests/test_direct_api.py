import asyncio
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
    clean_response,
    direct_answer_instructions,
    looks_like_prompt_echo,
    response_output_contract,
    response_output_issues,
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
        self.assertEqual(defaults.chat_max_concurrency, 8)

        instructions = "\n".join(direct_answer_instructions())
        self.assertIn("Task Response", instructions)
        self.assertIn("60 phút", instructions)
        self.assertIn("40 câu", instructions)

    def test_clean_response_strips_html_lists_and_detects_prompt_echo(self) -> None:
        raw_table = "| Kỹ năng | Chi tiết |\n|---|---|\n| Listening | <ul><li>Section 1</li><li>Section 2</li></ul> |"
        cleaned = clean_response(raw_table)
        self.assertNotIn("<ul>", cleaned)
        self.assertNotIn("<li>", cleaned)
        self.assertIn("Section 1; Section 2", cleaned)

        system_prompt = "\n".join(direct_answer_instructions())
        self.assertTrue(looks_like_prompt_echo(system_prompt[:300], system_prompt))
        self.assertTrue(
            looks_like_prompt_echo(
                "Thông tin chuẩn về kỳ thi IELTS (luôn tuân thủ chính xác): Listening ~30 phút",
                system_prompt,
            )
        )

        contract = response_output_contract(
            "Giải thích sự khác nhau giữa Academic và General.",
            "direct",
            allow_solution=True,
        )
        self.assertEqual(contract.language, "Vietnamese")
        issues = response_output_issues(
            "In IELTS Writing Task 1, you should not include personal opinions beyond the chart.",
            contract,
        )
        self.assertTrue(any("instead of Vietnamese" in issue for issue in issues))

    async def test_missing_writing_source_returns_concise_clarification(self) -> None:
        request = main.ChatRequest(
            session_id=uuid4(),
            message="Viết đoạn thân bài thứ 2 nối tiếp vào bài luận tôi vừa viết.",
        )
        missing = DirectSourceDecision(
            source="missing",
            attempts=1,
            duration_seconds=0.01,
            raw_output_preview='{"source":"missing"}',
        )
        with (
            patch.object(main, "classify_direct_source", AsyncMock(return_value=missing)),
            patch.object(main, "query_ollama_chat", AsyncMock()) as chat,
        ):
            answer, _ = await main.generate_direct_answer(request)

        self.assertIn("chưa có", answer.lower())
        self.assertEqual(chat.await_count, 0)

    async def test_inline_quoted_essay_skips_missing_source_rejection(self) -> None:
        request = main.ChatRequest(
            session_id=uuid4(),
            message=(
                "Chấm điểm và nhận xét chi tiết đoạn văn Task 2 sau, đồng thời viết lại:\n"
                "'In my opinion, studying abroad is good for young people because they can "
                "learn new culture and become independent, though it costs a lot of money.'"
            ),
        )
        with (
            patch.object(main, "classify_direct_source", AsyncMock()) as classifier,
            patch.object(
                main,
                "query_ollama_chat",
                AsyncMock(return_value="Nhận xét chi tiết theo 4 tiêu chí IELTS."),
            ) as chat,
        ):
            answer, _ = await main.generate_direct_answer(request)

        self.assertEqual(classifier.await_count, 0)
        self.assertEqual(chat.await_count, 1)
        self.assertIn("Nhận xét", answer)


class ChatStreamConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_stream_emits_heartbeats_and_releases_slot_before_streaming(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = SessionStore(Path(temp_dir), 5, 30)
            sem = asyncio.Semaphore(1)
            await sem.acquire()

            lock_states_during_generation: list[bool] = []
            lock_states_during_streaming: list[bool] = []

            async def release_queue_soon() -> None:
                await asyncio.sleep(0.05)
                sem.release()

            async def slow_answer(_req: main.ChatRequest) -> tuple[str, dict[str, object]]:
                lock_states_during_generation.append(sem.locked())
                await asyncio.sleep(0.05)
                return ("Câu trả lời hoàn chỉnh.", {})

            async def inspect_chunks(
                text: str, *, include_tokens: bool = True
            ):
                lock_states_during_streaming.append(sem.locked())
                yield main.stream_event("token", token=text)

            no_facts = UserFactExtractionDecision(
                facts=(),
                attempted=False,
                attempts=0,
                duration_seconds=0.0,
                raw_output_preview="",
            )
            req = main.ChatRequest(session_id=uuid4(), message="xin chào")
            releaser = asyncio.create_task(release_queue_soon())
            try:
                with (
                    patch.object(main, "CHAT_CONCURRENCY", sem),
                    patch.object(main, "STREAM_HEARTBEAT_SECONDS", 0.02),
                    patch.object(main, "get_session_store", return_value=store),
                    patch.object(
                        main,
                        "extract_user_facts",
                        AsyncMock(return_value=no_facts),
                    ),
                    patch.object(
                        main,
                        "generate_direct_answer",
                        side_effect=slow_answer,
                    ),
                    patch.object(
                        main,
                        "buffered_response_chunks",
                        side_effect=inspect_chunks,
                    ),
                ):
                    response = await main.chat_stream(req)
                    events = [
                        json.loads(line) async for line in response.body_iterator
                    ]
            finally:
                await releaser

            status_messages = [
                event["message"]
                for event in events
                if event.get("type") == "status"
            ]
            self.assertGreaterEqual(
                status_messages.count(
                    "Hệ thống đang xử lý lượt khác, vui lòng chờ..."
                ),
                2,
            )
            self.assertIn("Đang soạn câu trả lời...", status_messages)
            self.assertEqual(lock_states_during_generation, [True])
            self.assertEqual(lock_states_during_streaming, [False])
            self.assertFalse(sem.locked())
            self.assertEqual(events[-1]["type"], "done")


if __name__ == "__main__":
    unittest.main()
