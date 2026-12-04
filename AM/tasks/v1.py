import json
import logging
import random
import time
from datetime import timedelta
from pathlib import Path

import httpx
import requests
from ollama import ResponseError as OllamaResponseError

from celery import Task, shared_task
from celery.exceptions import Retry
from kombu.exceptions import EncodeError
from kombu.serialization import dumps as kombu_dumps
from django.conf import settings
from django.contrib.contenttypes.models import ContentType
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from rest_framework.response import Response

from AKMM.models import SubscriberAccountsModel
from AM.utils.v1.task_uploads import (
    cleanup_expired_uploads,
    cleanup_staged_uploads,
    load_task_payload,
    refresh_staged_uploads,
)
from AM.utils.v1.models_services import (
    InvalidModelOutputError,
    RetryableStructuredOutputError,
)
from AM.utils.v1.v1 import (
    get_risk,
    get_construct_analysis,
    get_cosine_similarity,
    get_report_comparison,
    get_report_summary,
    get_vector_embedding,
)
from PAM.models import AMTaskRecord, AuditLogModel
from PAM.utils import create_audit_log
from PROBITASAPI.redis import r


logger = logging.getLogger(__name__)


@shared_task(name="AM.tasks.v1.calculate_risk_task")
def calculate_risk_task(project_participants, project_name, project_start_date):
    """Run the existing risk calculation on the CPU worker queue."""
    return get_risk(project_participants, project_name, project_start_date)


class AMTaskProcessingError(Exception):
    """Sanitized failure marker; do not put input-derived exception text in result storage."""


class AMTaskSerializationError(AMTaskProcessingError):
    """Raised when a task result cannot be stored with Celery's JSON serializer."""


class AMTaskSuccessTask(Task):
    """Finalize audit metadata only after Celery has stored the task result."""

    def on_success(self, retval, task_id, args, kwargs):
        action_by_task = {
            "AM.tasks.v1.get_report_summary_task": AuditLogModel.AuditAction.REPORT_SUMMARY,
            "AM.tasks.v1.get_construct_analysis_task": AuditLogModel.AuditAction.CONSTRUCT_ANALYSIS,
            "AM.tasks.v1.get_vector_embedding_task": AuditLogModel.AuditAction.REPORTS_VECTOR_EMBEDDINGS,
            "AM.tasks.v1.get_reports_comparison_task": AuditLogModel.AuditAction.REPORTS_COMPARISON,
            "AM.tasks.v1.get_cosine_similarity_task": AuditLogModel.AuditAction.VECTOR_COMPARISON,
        }
        action = action_by_task.get(self.name)
        if action is None or not args:
            return

        try:
            actor_type = ContentType.objects.get_for_model(SubscriberAccountsModel)
            _write_audit_log(
                actor_type=actor_type,
                actor_id=str(args[0]),
                action=action,
                status=AuditLogModel.AuditStatus.SUCCESS,
            )
            _update_task_record(
                task_id,
                AMTaskRecord.Status.SUCCEEDED,
                timezone.now() + timedelta(seconds=settings.AM_TASK_RESULT_TTL_SECONDS),
            )
            try:
                r.publish("dashboard_event", json.dumps({"event": "dashboard.updated"}))
            except Exception:
                logger.exception("Unable to publish AM task success dashboard update.")
        except Exception:
            # Celery has already stored the result; metadata errors must not
            # turn a successful analytical result into a failed task.
            logger.exception("Unable to finalize successful AM task metadata.")


def _safe_failure_metadata(exc, task_id):
    """Return concise diagnostics without storing exception or payload contents."""
    if isinstance(exc, InvalidModelOutputError):
        code = exc.error_code
        detail = exc.diagnostic_detail
    elif isinstance(exc, AMTaskSerializationError):
        code = "task_result_serialization_error"
        detail = "The analytical result could not be encoded with the configured JSON serializer."
    elif isinstance(exc, httpx.ReadTimeout):
        code = "ollama_read_timeout"
        detail = (
            "Ollama did not finish responding within the configured LLM read timeout "
            f"({settings.AM_OLLAMA_LLM_READ_TIMEOUT_SECONDS:g} seconds)."
        )
    elif isinstance(exc, httpx.ConnectTimeout):
        code = "ollama_connect_timeout"
        detail = "The worker could not establish a connection to the Ollama endpoint in time."
    elif isinstance(exc, httpx.NetworkError):
        code = "ollama_network_error"
        detail = "The worker lost or could not establish network communication with Ollama."
    elif isinstance(exc, OllamaResponseError):
        code = "ollama_http_error"
        detail = f"Ollama returned HTTP {exc.status_code}. See worker logs for upstream diagnostics."
    elif isinstance(exc, requests.Timeout):
        code = "source_document_timeout"
        detail = "A source document URL did not respond before the configured download timeout."
    elif isinstance(exc, requests.HTTPError):
        response_status = exc.response.status_code if exc.response is not None else "unknown"
        code = "source_document_http_error"
        detail = f"A source document URL returned HTTP {response_status}."
    else:
        code = "analytical_task_error"
        exception_type = type(exc).__name__
        if not exception_type.isidentifier():
            exception_type = "UnknownError"
        detail = f"The task raised {exception_type}. See worker logs around this task's timestamp."

    if task_id:
        detail = f"Task {task_id}: {detail}"
    return code[:80], detail[:500]


def _ensure_json_task_result(result, action):
    try:
        kombu_dumps(result, serializer="json")
    except EncodeError:
        raise AMTaskSerializationError(
            f"{action} returned a value that is not JSON serializable."
        ) from None
    return result


def _update_task_record(task_id, state, result_expires_at=None):
    now = timezone.now()
    fields = {
        "status": state,
        "updated_at": now,
        "metadata_expires_at": now + timedelta(
            seconds=settings.AM_TASK_METADATA_TTL_SECONDS
        ),
    }
    if result_expires_at is not None:
        fields["result_expires_at"] = result_expires_at
    try:
        AMTaskRecord.objects.filter(task_id=task_id).update(**fields)
    except Exception:
        logger.exception("Unable to update AM task operational metadata.")


def _write_audit_log(**values):
    try:
        create_audit_log(**values)
    except Exception:
        logger.exception("Unable to write AM task audit metadata.")


def _is_transient(exc):
    if isinstance(exc, OllamaResponseError):
        # Ollama also uses 500 for buffer, model, and schema errors.
        return exc.status_code in {408, 429, 502, 503, 504}
    if isinstance(exc, requests.HTTPError):
        return exc.response is not None and exc.response.status_code in {
            408, 429, 502, 503, 504
        }
    return isinstance(exc, (
        ConnectionError,  # Ollama wraps HTTPX ConnectError in the built-in type.
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    ))


def execute_audited_task(task, user_id, action, operation, task_payload_path):
    task_started_at = time.monotonic()
    started_at = timezone.now()
    attempt = task.request.retries + 1
    try:
        enqueued_at = AMTaskRecord.objects.filter(
            task_id=task.request.id
        ).values_list("created_at", flat=True).first()
    except Exception:
        enqueued_at = None
        logger.warning("Unable to determine AM task submission time.")
    lifetime_at_start = (
        max(0.0, (started_at - enqueued_at).total_seconds())
        if enqueued_at is not None else None
    )
    eta = parse_datetime(task.request.eta) if task.request.eta else None
    retry_start_lag = max(0.0, (started_at - eta).total_seconds()) if eta else None
    logger.info(
        "AM task started: action=%s attempt=%s initial_queue_wait_seconds=%s "
        "retry_start_lag_seconds=%s lifetime_at_start_seconds=%s",
        action, attempt, lifetime_at_start if attempt == 1 else None,
        retry_start_lag, lifetime_at_start,
    )
    audit_data = None
    task_directory = Path(task_payload_path).parent
    preserve_payload_for_retry = False

    try:
        refresh_staged_uploads(task_directory)
        _update_task_record(task.request.id, AMTaskRecord.Status.PROCESSING)
        try:
            r.publish("dashboard_event", json.dumps({"event": "dashboard.updated"}))
        except Exception:
            logger.exception("Unable to publish AM task start dashboard update.")
        cleanup_expired_uploads()
        audit_data = {
            "actor_type": ContentType.objects.get_for_model(SubscriberAccountsModel),
            "actor_id": user_id,
            "action": action,
        }
        if attempt == 1:
            _write_audit_log(**audit_data, status=AuditLogModel.AuditStatus.PROCESSING)
        result = operation()
        if result is None or (isinstance(result, Response) and result.status_code >= 400):
            raise AMTaskProcessingError("The operation did not return a successful result.")

        serialization_started_at = time.monotonic()
        if isinstance(result, Response):
            result = result.data
        result = _ensure_json_task_result(result, action)
        logger.info(
            "AM JSON result check: action=%s duration_seconds=%.3f",
            action, time.monotonic() - serialization_started_at,
        )

        return result
    except Exception as exc:
        request_headers = getattr(task.request, "headers", None) or {}
        invalid_structured_output_retry_used = bool(
            request_headers.get("am_invalid_structured_output_retry")
            or request_headers.get("am_invalid_construct_output_retry")
        )
        retry_invalid_structured_output = (
            isinstance(exc, RetryableStructuredOutputError)
            and action in {
                AuditLogModel.AuditAction.CONSTRUCT_ANALYSIS,
                AuditLogModel.AuditAction.REPORT_SUMMARY,
            }
            and not invalid_structured_output_retry_used
        )
        retry_transient_failure = (
            _is_transient(exc) and task.request.retries < task.max_retries
        )
        if retry_invalid_structured_output or retry_transient_failure:
            if retry_invalid_structured_output:
                countdown = 5 + random.randint(0, 5)
                retry_reason = "invalid_structured_output"
            else:
                countdown = min(30 * (2 ** task.request.retries), 300)
                countdown += random.randint(0, 10)
                retry_reason = type(exc).__name__
            logger.info(
                "AM task scheduling retry: action=%s attempt=%s retry_delay_seconds=%s "
                "reason=%s error_type=%s", action, attempt, countdown,
                retry_reason, type(exc).__name__,
            )
            try:
                retry_options = {
                    "exc": AMTaskProcessingError(
                        "The AM operation returned an invalid result or encountered a transient failure."
                    ),
                    "countdown": countdown,
                    "expires": started_at + timedelta(seconds=settings.AM_TEMP_UPLOAD_TTL_SECONDS),
                }
                if retry_invalid_structured_output:
                    retry_options["headers"] = {
                        **request_headers,
                        "am_invalid_structured_output_retry": True,
                    }
                raise task.retry(**retry_options)
            except Retry:
                preserve_payload_for_retry = True
                raise
            except Exception as retry_error:
                logger.error("AM retry submission failed: error_type=%s", type(retry_error).__name__)

        if audit_data:
            error_code, error_detail = _safe_failure_metadata(exc, task.request.id)
            _write_audit_log(
                **audit_data,
                status=AuditLogModel.AuditStatus.FAILED,
                error_code=error_code,
                error_detail=error_detail,
            )
        _update_task_record(task.request.id, AMTaskRecord.Status.FAILED)
        logger.error("AM task failed: action=%s error_type=%s", action, type(exc).__name__)
        raise AMTaskProcessingError("The AM task failed.") from None
    finally:
        if not preserve_payload_for_retry:
            cleanup_staged_uploads(task_directory)
            try:
                r.publish("dashboard_event", json.dumps({"event": "dashboard.updated"}))
            except Exception:
                logger.exception("Unable to publish AM dashboard update.")
        attempt_seconds = time.monotonic() - task_started_at
        logger.info(
            "AM task attempt ended: action=%s attempt=%s attempt_seconds=%.3f "
            "task_lifetime_seconds=%s retry_scheduled=%s",
            action, attempt, attempt_seconds,
            lifetime_at_start + attempt_seconds if lifetime_at_start is not None else None,
            preserve_payload_for_retry,
        )


@shared_task(bind=True, base=AMTaskSuccessTask, max_retries=3)
def get_report_summary_task(self, user_id, task_payload_path):
    def operation():
        payload = load_task_payload(task_payload_path)
        return get_report_summary(
            payload.get("report_files", []),
            payload.get("report_files_urls", []),
        )

    return execute_audited_task(
        self,
        user_id,
        AuditLogModel.AuditAction.REPORT_SUMMARY,
        operation,
        task_payload_path,
    )


@shared_task(bind=True, base=AMTaskSuccessTask, max_retries=3)
def get_construct_analysis_task(self, user_id, task_payload_path):
    def operation():
        payload = load_task_payload(task_payload_path)
        return get_construct_analysis(
            payload.get("report_files", []),
            payload.get("report_images", []),
            payload.get("report_image_urls", []),
            payload.get("hr_assessments", {}),
            report_files_urls=payload.get("report_files_urls", []),
        )

    return execute_audited_task(
        self,
        user_id,
        AuditLogModel.AuditAction.CONSTRUCT_ANALYSIS,
        operation,
        task_payload_path,
    )


@shared_task(bind=True, base=AMTaskSuccessTask, max_retries=3)
def get_vector_embedding_task(self, user_id, task_payload_path):
    def operation():
        payload = load_task_payload(task_payload_path)
        return get_vector_embedding(payload["report_summary"])

    return execute_audited_task(
        self,
        user_id,
        AuditLogModel.AuditAction.REPORTS_VECTOR_EMBEDDINGS,
        operation,
        task_payload_path,
    )


@shared_task(bind=True, base=AMTaskSuccessTask, max_retries=3)
def get_reports_comparison_task(self, user_id, task_payload_path):
    def operation():
        payload = load_task_payload(task_payload_path)
        return get_report_comparison(
            payload.get("report_files", {}),
            payload.get("report_files_urls", {}),
        )

    return execute_audited_task(
        self,
        user_id,
        AuditLogModel.AuditAction.REPORTS_COMPARISON,
        operation,
        task_payload_path,
    )


@shared_task(bind=True, base=AMTaskSuccessTask, max_retries=3)
def get_cosine_similarity_task(self, user_id, task_payload_path):
    def operation():
        payload = load_task_payload(task_payload_path)
        return get_cosine_similarity(payload["reports_vector"])

    return execute_audited_task(
        self,
        user_id,
        AuditLogModel.AuditAction.VECTOR_COMPARISON,
        operation,
        task_payload_path,
    )
