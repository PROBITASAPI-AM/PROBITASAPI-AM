import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from django.conf import settings
from django.contrib.contenttypes.models import ContentType
from django.utils import timezone

from PAM.models import AMTaskRecord


_UPLOAD_MARKER = "__probitas_am_staged_upload__"


def _upload_root():
    return Path(settings.AM_TEMP_UPLOAD_DIR).expanduser().resolve()


def _valid_task_directory(directory):
    if not directory:
        return None
    root = _upload_root()
    candidate = Path(directory).resolve()
    if candidate.parent != root or not candidate.name.startswith("probitas-am-upload-"):
        return None
    return candidate


def cleanup_staged_uploads(directory):
    candidate = _valid_task_directory(directory)
    if candidate:
        shutil.rmtree(candidate, ignore_errors=True)


def refresh_staged_uploads(directory):
    candidate = _valid_task_directory(directory)
    if candidate is None:
        raise ValueError("Invalid AM task directory.")
    os.utime(candidate)


def cleanup_expired_uploads():
    """Remove orphaned task envelopes and staged files after their queue TTL."""
    root = _upload_root()
    if not root.exists():
        return

    cutoff = time.time() - settings.AM_TEMP_UPLOAD_TTL_SECONDS
    for candidate in root.glob("probitas-am-upload-*"):
        try:
            if candidate.is_dir() and candidate.stat().st_mtime < cutoff:
                cleanup_staged_uploads(candidate)
        except FileNotFoundError:
            continue


def stage_task_payload(payload):
    """Persist one short-lived task envelope; Celery receives only its path.

    Uploaded bytes are stored as private files in the envelope directory and
    represented by relative markers in payload.json. All other validated input
    fields are written to that same private envelope instead of the queue.
    """
    root = _upload_root()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    cleanup_expired_uploads()

    directory = Path(tempfile.mkdtemp(prefix="probitas-am-upload-", dir=root))
    os.chmod(directory, 0o700)
    counter = 0

    def stage(value):
        nonlocal counter
        if isinstance(value, dict):
            return {str(key): stage(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [stage(item) for item in value]
        if isinstance(value, (date, datetime)):
            return value.isoformat()
        if not (hasattr(value, "chunks") and hasattr(value, "name")):
            return value

        counter += 1
        relative_name = f"upload-{counter:06d}-{uuid.uuid4().hex}.bin"
        path = directory / relative_name
        with path.open("xb") as output:
            os.chmod(path, 0o600)
            for chunk in value.chunks():
                output.write(chunk)
        return {_UPLOAD_MARKER: relative_name}

    try:
        staged_payload = stage(payload)
        payload_path = directory / "payload.json"
        with payload_path.open("x", encoding="utf-8") as output:
            os.chmod(payload_path, 0o600)
            json.dump(staged_payload, output, separators=(",", ":"), ensure_ascii=False)
        return str(payload_path), str(directory)
    except Exception:
        cleanup_staged_uploads(directory)
        raise


def load_task_payload(payload_path):
    """Read a staged task payload and restore staged upload bytes in worker memory."""
    payload_path = Path(payload_path).resolve(strict=True)
    directory = payload_path.parent
    if (
        directory.parent != _upload_root()
        or not directory.name.startswith("probitas-am-upload-")
        or payload_path.name != "payload.json"
    ):
        raise ValueError("Invalid AM task payload reference.")

    with payload_path.open("r", encoding="utf-8") as source:
        payload = json.load(source)

    def restore(value):
        if isinstance(value, dict):
            if set(value) == {_UPLOAD_MARKER}:
                relative_name = value[_UPLOAD_MARKER]
                if not isinstance(relative_name, str) or Path(relative_name).name != relative_name:
                    raise ValueError("Invalid staged AM upload reference.")
                upload_path = (directory / relative_name).resolve(strict=True)
                if upload_path.parent != directory:
                    raise ValueError("Invalid staged AM upload path.")
                return upload_path.read_bytes()
            return {key: restore(item) for key, item in value.items()}
        if isinstance(value, list):
            return [restore(item) for item in value]
        return value

    return restore(payload)


def enqueue_staged_task(task, actor, endpoint, payload_path, upload_directory):
    """Create owner metadata and enqueue only the task ID and envelope path."""
    now = timezone.now()
    AMTaskRecord.objects.filter(metadata_expires_at__lte=now).delete()
    task_id = uuid.uuid4()
    record = AMTaskRecord.objects.create(
        task_id=task_id,
        actor_type=ContentType.objects.get_for_model(actor),
        actor_id=str(actor.pk),
        endpoint=endpoint,
        status=AMTaskRecord.Status.QUEUED,
        metadata_expires_at=now + timedelta(seconds=settings.AM_TASK_METADATA_TTL_SECONDS),
    )

    try:
        task.apply_async(
            task_id=str(task_id),
            args=(str(actor.pk), payload_path),
            expires=settings.AM_TEMP_UPLOAD_TTL_SECONDS,
        )
    except Exception:
        record.delete()
        cleanup_staged_uploads(upload_directory)
        raise
    return str(task_id)
