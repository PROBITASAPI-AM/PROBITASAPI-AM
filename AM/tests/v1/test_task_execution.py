import logging
from datetime import timedelta
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx
from celery.app.trace import logger as celery_trace_logger
from celery.exceptions import Retry
from django.utils import timezone
from ollama import ResponseError

from AM.tasks import v1
from AM.utils.v1.models_services import InvalidModelOutputError
from PAM.models import AMTaskRecord, AuditLogModel


class TaskExecutionTests(TestCase):
    def setUp(self):
        self.now = timezone.now()
        self.task = Mock(
            request=SimpleNamespace(id="task", retries=0, eta=None),
            max_retries=3,
        )
        self.task.retry.side_effect = Retry()
        self.record = self.start_patch("AMTaskRecord.objects.filter")
        self.record.return_value.values_list.return_value.first.return_value = (
            self.now - timedelta(seconds=400)
        )
        self.update = self.start_patch("_update_task_record")
        self.content_type = self.start_patch("ContentType.objects.get_for_model")
        self.audit_log = self.start_patch("_write_audit_log")
        self.start_patch("cleanup_expired_uploads")
        self.start_patch("refresh_staged_uploads")
        self.cleanup = self.start_patch("cleanup_staged_uploads")
        self.start_patch("r.publish")
        self.start_patch("timezone.now").return_value = self.now
        self.start_patch("random.randint").return_value = 3

    def start_patch(self, path):
        patcher = patch(f"AM.tasks.v1.{path}")
        self.addCleanup(patcher.stop)
        return patcher.start()

    def execute(self, error):
        operation = Mock(side_effect=error)
        try:
            return v1.execute_audited_task(
                self.task, "actor", "report_summary", operation, "/tmp/task/payload.json",
            )
        finally:
            operation.assert_called_once_with()

    def test_deterministic_model_errors_fail_without_retry(self):
        for error in (InvalidModelOutputError("empty"), ResponseError("unsupported", 400)):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(v1.AMTaskProcessingError):
                    self.execute(error)
                self.task.retry.assert_not_called()
                self.update.assert_called_with("task", AMTaskRecord.Status.FAILED)

    def test_transient_error_retries_with_sanitized_exception_and_keeps_payload(self):
        with self.assertRaises(Retry):
            self.execute(httpx.ConnectTimeout("sensitive details"))
        kwargs = self.task.retry.call_args.kwargs
        self.assertEqual(kwargs["countdown"], 33)
        self.assertNotIn("sensitive details", str(kwargs["exc"]))
        self.cleanup.assert_not_called()

    def test_retry_exhaustion_marks_task_failed_and_cleans_up(self):
        self.task.request.retries = 3
        with self.assertRaises(v1.AMTaskProcessingError):
            self.execute(ResponseError("temporary", 503))
        self.task.retry.assert_not_called()
        self.update.assert_called_with("task", AMTaskRecord.Status.FAILED)
        self.cleanup.assert_called_once()

    def test_retry_publish_failure_marks_task_failed(self):
        self.task.retry.side_effect = RuntimeError("publish failed")
        with self.assertRaises(v1.AMTaskProcessingError):
            self.execute(ConnectionError("temporary"))
        self.update.assert_called_with("task", AMTaskRecord.Status.FAILED)
        self.cleanup.assert_called_once()

    def test_retry_lag_is_measured_from_eta_and_lifetime_from_submission(self):
        self.task.request.retries = 1
        self.task.request.eta = (self.now - timedelta(seconds=2)).isoformat()
        with self.assertLogs(v1.logger, level="INFO") as logs, self.assertRaises(Retry):
            self.execute(httpx.ReadTimeout("temporary"))
        self.assertIn(
            "initial_queue_wait_seconds=None retry_start_lag_seconds=2.0 "
            "lifetime_at_start_seconds=400.0",
            logs.output[0],
        )
        self.assertIn("retry_delay_seconds=63", logs.output[1])

    def test_celery_trace_does_not_log_success_result_at_info(self):
        self.assertFalse(celery_trace_logger.isEnabledFor(logging.INFO))

    def test_success_metadata_is_deferred_until_celery_success_hook(self):
        operation = Mock(return_value={"construct_analysis": {"status": "Supported"}})
        result = v1.execute_audited_task(
            self.task, "actor", AuditLogModel.AuditAction.CONSTRUCT_ANALYSIS,
            operation, "/tmp/task/payload.json",
        )

        self.assertEqual(result, {"construct_analysis": {"status": "Supported"}})
        self.update.assert_called_once_with("task", AMTaskRecord.Status.PROCESSING)
        self.audit_log.assert_called_once_with(
            actor_type=self.content_type.return_value,
            actor_id="actor",
            action=AuditLogModel.AuditAction.CONSTRUCT_ANALYSIS,
            status=AuditLogModel.AuditStatus.PROCESSING,
        )

        task = SimpleNamespace(name="AM.tasks.v1.get_construct_analysis_task")
        v1.AMTaskSuccessTask.on_success(
            task, result, "task", ("actor", "/tmp/task/payload.json"), {},
        )

        self.update.assert_called_with(
            "task", AMTaskRecord.Status.SUCCEEDED, self.now + timedelta(
                seconds=v1.settings.AM_TASK_RESULT_TTL_SECONDS
            ),
        )
        self.assertEqual(self.audit_log.call_count, 2)
        self.assertEqual(
            self.audit_log.call_args.kwargs["status"],
            AuditLogModel.AuditStatus.SUCCESS,
        )
