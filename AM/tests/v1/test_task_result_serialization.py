import json
import unittest
import uuid
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from celery import states
from django.contrib.contenttypes.models import ContentType
from django.test import override_settings
from django.utils import timezone
from kombu.exceptions import EncodeError
from kombu.serialization import dumps
from ollama import ChatResponse, EmbedResponse, Message
from rest_framework.renderers import JSONRenderer
from rest_framework.test import APIRequestFactory, force_authenticate

from AM.interfaces.v1 import (
    ConstructAnalysisInterface,
    ReportComparisonsInterface,
    ReportSummaryInterface,
)
from AM.tasks.v1 import AMTaskSerializationError, _ensure_json_task_result
from AM.utils.v1 import models_services
from AM.utils.v1 import supplementaries
from AM.views.v1 import AMTaskStatus
from PAM.models import AMTaskRecord


def _chat_response(content="", *, thinking="", done=True, done_reason="stop"):
    return ChatResponse(
        model="qwen3.5:9b",
        message=Message(
            role="assistant",
            content=json.dumps(content) if not isinstance(content, str) else content,
            thinking=thinking,
        ),
        done=done,
        done_reason=done_reason,
    )


class StructuredOllamaResponseTests(unittest.TestCase):
    def test_construct_analysis_extracts_and_validates_chat_content(self):
        expected = {
            "status": "Supported",
            "construct1": {"score": 0.2},
            "construct2": {"score": 0.3},
            "construct3": {"score": 0.4},
            "construct4": {"score": 0.5},
        }
        response = _chat_response(expected)

        with (
            patch.object(models_services, "get_text_from_pdf", return_value="report text"),
            patch.object(models_services.llm_client, "chat", return_value=response),
        ):
            result = models_services.get_construct_analysis(
                [b"pdf bytes"], [], [], [], {"hr-1": "Assessment"}
            )

        self.assertEqual(result.data, {"construct_analysis": expected})
        dumps(result.data, serializer="json")
        self.assertIsInstance(
            ConstructAnalysisInterface.model_validate(result.data["construct_analysis"]),
            ConstructAnalysisInterface,
        )

    def test_malformed_construct_output_fails_schema_validation(self):
        malformed = {
            "status": "Supported",
            "construct1": {"score": 1.2},
            "construct2": {"score": 0.3},
            "construct3": {"score": 0.4},
            "construct4": {"score": 0.5},
        }
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="report text"),
            patch.object(models_services.llm_client, "chat", return_value=_chat_response(malformed)),
        ):
            with self.assertRaises(models_services.InvalidModelOutputError):
                models_services.get_construct_analysis([b"pdf bytes"], [], [], [], {})

    def test_report_summary_returns_its_existing_schema_shape(self):
        expected = {"report_summary": "A concise, factual summary."}
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="report text"),
            patch.object(models_services.llm_client, "chat", return_value=_chat_response(expected)),
        ):
            result = models_services.get_report_summary([b"pdf bytes"], [])

        self.assertEqual(result.data, {"report_summary": expected})
        self.assertEqual(
            ReportSummaryInterface.model_validate(result.data["report_summary"]).report_summary,
            expected["report_summary"],
        )
        dumps(result.data, serializer="json")

    def test_schema_valid_reasoning_channel_document_is_rejected(self):
        response = _chat_response(thinking=json.dumps({"report_summary": "Synthetic."}))
        with self.assertRaises(models_services.InvalidModelOutputError):
            models_services._validated_chat_content(response, ReportSummaryInterface)

    def test_malformed_json_is_rejected(self):
        with self.assertRaisesRegex(models_services.InvalidModelOutputError, "invalid structured"):
            models_services._validated_chat_content(
                _chat_response('{"report_summary":'), ReportSummaryInterface,
            )

    def test_incomplete_response_is_rejected(self):
        with self.assertRaisesRegex(models_services.InvalidModelOutputError, "incomplete"):
            models_services._validated_chat_content(
                _chat_response({"report_summary": "Synthetic."}, done=False),
                ReportSummaryInterface,
            )

    @override_settings(
        AM_REPORT_SUMMARY_THINK=True, AM_OLLAMA_NUM_CTX=8192,
        AM_OLLAMA_NUM_PREDICT=512, AM_OLLAMA_KEEP_ALIVE="10m",
    )
    def test_summary_sends_schema_options_and_retains_low_thinking(self):
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="synthetic report"),
            patch.object(models_services.llm_client, "chat", return_value=_chat_response(
                {"report_summary": "Synthetic summary."}
            )) as chat,
        ):
            models_services.get_report_summary([b"pdf"], [])
        sent = chat.call_args.kwargs
        self.assertEqual(sent["format"], ReportSummaryInterface.model_json_schema())
        self.assertEqual(sent["options"], {"num_ctx": 8192, "num_predict": 512})
        self.assertEqual(sent["keep_alive"], "10m")
        self.assertEqual(sent["think"], "low")
        self.assertIs(sent["stream"], False)

    @override_settings(
        AM_REPORT_SUMMARY_THINK=None,
        AM_OLLAMA_NUM_CTX=8192,
        AM_OLLAMA_NUM_PREDICT=8192,
        AM_OLLAMA_KEEP_ALIVE=None,
    )
    def test_summary_uses_expanded_token_limits_and_low_thinking(self):
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="synthetic report"),
            patch.object(models_services.llm_client, "chat", return_value=_chat_response(
                {"report_summary": "Synthetic summary."}
            )) as chat,
        ):
            models_services.get_report_summary([b"pdf"], [])

        self.assertEqual(chat.call_args.kwargs["think"], "low")
        self.assertEqual(chat.call_args.kwargs["options"], {"num_ctx": 8192, "num_predict": 8192})
        self.assertIs(chat.call_args.kwargs["stream"], False)

    @override_settings(
        AM_CONSTRUCT_ANALYSIS_THINK=True,
        AM_OLLAMA_NUM_CTX=8192,
        AM_OLLAMA_NUM_PREDICT=8192,
        AM_OLLAMA_KEEP_ALIVE=None,
    )
    def test_construct_analysis_uses_expanded_token_limits_and_low_thinking(self):
        construct_result = {
            "status": "Supported",
            "construct1": {"score": 0.2},
            "construct2": {"score": 0.3},
            "construct3": {"score": 0.4},
            "construct4": {"score": 0.5},
        }
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="synthetic report"),
            patch.object(models_services.llm_client, "chat", return_value=_chat_response(
                construct_result
            )) as chat,
        ):
            models_services.get_construct_analysis([b"pdf"], [], [], [], {})

        self.assertEqual(chat.call_args.kwargs["think"], "low")
        self.assertEqual(chat.call_args.kwargs["options"], {"num_ctx": 8192, "num_predict": 8192})
        self.assertIs(chat.call_args.kwargs["stream"], False)

    def test_concurrent_requests_keep_analytical_results_separate(self):
        barrier = Barrier(2)

        def chat(**kwargs):
            barrier.wait(timeout=5)
            prompt = kwargs["messages"][0]["content"]
            label = "synthetic A" if "synthetic A" in prompt else "synthetic B"
            return _chat_response({"report_summary": label})

        def summarize(label):
            return models_services.get_report_summary([label.encode()], []).data

        with (
            patch.object(models_services, "get_text_from_pdf", side_effect=bytes.decode),
            patch.object(models_services.llm_client, "chat", side_effect=chat),
            ThreadPoolExecutor(max_workers=2) as workers,
        ):
            labels = ["synthetic A", "synthetic B"]
            self.assertEqual(
                list(workers.map(summarize, labels)),
                [{"report_summary": {"report_summary": label}} for label in labels],
            )

    def test_empty_model_response_is_rejected(self):
        with self.assertRaisesRegex(
            models_services.InvalidModelOutputError,
            "no structured content for ReportSummaryInterface",
        ):
            models_services._validated_chat_content(
                _chat_response(), ReportSummaryInterface
            )

    def test_reasoning_only_non_json_response_is_rejected(self):
        with self.assertRaises(models_services.InvalidModelOutputError):
            models_services._validated_chat_content(
                _chat_response(thinking="The report appears to describe an event."),
                ReportSummaryInterface,
            )

    def test_generation_limit_is_rejected_even_with_valid_json(self):
        valid_summary = json.dumps({"report_summary": "A factual summary."})
        response = _chat_response(content=valid_summary, done_reason="length")
        with self.assertRaises(models_services.InvalidModelOutputError):
            models_services._validated_chat_content(response, ReportSummaryInterface)

    def test_report_comparison_returns_schema_validated_json(self):
        expected = {"report_comparison": {"R1": {"R2": "Similar"}}}
        with (
            patch.object(models_services, "get_text_from_pdf", return_value="report text"),
            patch.object(
                models_services.llm_client,
                "chat",
                return_value=_chat_response(expected),
            ) as chat,
        ):
            result = models_services.get_report_comparison(
                {"R1": b"pdf one", "R2": b"pdf two"}, {}
            )

        self.assertEqual(result.data, expected)
        self.assertIsNone(chat.call_args.kwargs["think"])
        ReportComparisonsInterface.model_validate(result.data)
        dumps(result.data, serializer="json")

    def test_embedding_returns_one_json_compatible_numeric_vector(self):
        with patch.object(
            models_services.text_embedding_client,
            "embed",
            return_value=EmbedResponse(model="qwen3-embedding:8b", embeddings=[[0.1, 0.2, 0.3]]),
        ):
            result = models_services.get_vector_embedding("summary")

        self.assertEqual(result.data, {"vector_embedding": [0.1, 0.2, 0.3]})
        dumps(result.data, serializer="json")

    def test_cosine_similarity_task_payload_is_json_compatible(self):
        with patch.object(supplementaries.r, "publish"):
            result = supplementaries.get_cosine_similarity(
                {"R1": [1.0, 0.0], "R2": [0.8, 0.2]}
            )

        self.assertEqual(result.data["similar_reports"][0]["report_id_1"], "R1")
        self.assertIsInstance(result.data["similar_reports"][0]["similarity"], float)
        dumps(result.data, serializer="json")

    def test_cosine_similarity_rejects_non_finite_vector_input(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            supplementaries.get_cosine_similarity(
                {"R1": [1.0, 0.0], "R2": [float("nan"), 0.2]}
            )


class CeleryTaskResultSerializationTests(unittest.TestCase):
    def test_nested_chat_response_is_rejected_before_task_success(self):
        raw_result = {"construct_analysis": _chat_response({"status": "Supported"})}
        with self.assertRaises(AMTaskSerializationError):
            _ensure_json_task_result(raw_result, "construct_analysis")
        with self.assertRaises(EncodeError):
            dumps(raw_result, serializer="json")

    def test_normalized_construct_result_uses_celery_json_serializer(self):
        value = {
            "construct_analysis": {
                "status": "Supported",
                "construct1": {"score": 0.2},
                "construct2": {"score": 0.3},
                "construct3": {"score": 0.4},
                "construct4": {"score": 0.5},
            }
        }
        self.assertIs(_ensure_json_task_result(value, "construct_analysis"), value)
        content_type, encoding, serialized = dumps(value, serializer="json")
        self.assertEqual(content_type, "application/json")
        self.assertEqual(json.loads(serialized), value)

    def poll(
        self, backend_state, *, record_status=AMTaskRecord.Status.PROCESSING,
        stale=False, expired_result=False,
    ):
        task_id = uuid.uuid4()
        now = timezone.now()
        expected_result = {
            "construct_analysis": {
                "status": "Supported",
                "construct1": {"score": 0.2},
                "construct2": {"score": 0.3},
                "construct3": {"score": 0.4},
                "construct4": {"score": 0.5},
            }
        }
        task_record = SimpleNamespace(
            status=record_status,
            metadata_expires_at=now + timedelta(hours=1),
            result_expires_at=now if expired_result else now + timedelta(minutes=15),
            updated_at=now - timedelta(days=2) if stale else now,
            task_id=task_id,
        )
        user = SimpleNamespace(pk=42, is_authenticated=True)
        request = APIRequestFactory().get(f"/v1/api/tasks/{task_id}/")
        force_authenticate(request, user=user)

        with (
            patch.object(ContentType.objects, "get_for_model", return_value="subscriber-type"),
            patch.object(AMTaskRecord.objects, "filter") as task_filter,
            patch("AM.views.v1.cleanup_expired_uploads"),
            patch("AM.views.v1.AsyncResult") as async_result,
            patch.object(AMTaskStatus, "check_throttles", return_value=None),
        ):
            task_filter.return_value.first.return_value = task_record
            async_result.return_value.state = backend_state
            async_result.return_value.result = expected_result

            response = AMTaskStatus.as_view()(request, task_id=task_id)

        return response, expected_result

    def test_completed_result_is_retrievable_even_if_record_is_processing(self):
        response, expected_result = self.poll(states.SUCCESS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "succeeded")
        self.assertEqual(response.data["result"], expected_result)
        rendered = JSONRenderer().render(response.data)
        self.assertEqual(json.loads(rendered)["result"], expected_result)

    def test_backend_failure_and_revocation_are_terminal(self):
        for state in (states.FAILURE, states.REVOKED):
            with self.subTest(state=state):
                response, _ = self.poll(state)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.data["status"], "failed")
                self.assertNotIn("result", response.data)

    def test_retry_and_started_use_existing_processing_status(self):
        for state in (states.RETRY, states.STARTED):
            with self.subTest(state=state):
                response, _ = self.poll(state)
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.data["status"], "processing")

    def test_stale_processing_without_backend_result_is_terminal(self):
        response, _ = self.poll(states.PENDING, stale=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "failed")

    def test_missing_backend_result_after_retention_window_is_expired(self):
        response, _ = self.poll(
            states.PENDING, record_status=AMTaskRecord.Status.SUCCEEDED, expired_result=True,
        )
        self.assertEqual(response.status_code, 410)
