
from datetime import timedelta

from rest_framework.views import APIView
from rest_framework.permissions import IsAuthenticated
from celery import states
from celery.result import AsyncResult
from django.conf import settings
from django.utils import timezone
from PROBITASAPI.permissions import IsAPIAdmin
from rest_framework.response import Response
from rest_framework import status
from PROBITASAPI.throttles import (
    AMTaskPollBurstThrottle,
    AMTaskPollSustainedThrottle,
    PrimaryBurstUserRateThrottle,
    PrimarySustainedUserRateThrottle,
    SecondaryBurstThrottle,
    SecondarySustainedThrottle,
)
from ..serializers.v1 import (
    CalculateRiskSerializer,
    ConflictofInterestScreeningSerializer,
    ConstructAnalysisSerializer,
    ReportVectorEmbeddingSerializer,
    ReportSummarySerializer,
    ReportsComparisonSerializer,
    VectorsComparisonSerializer,
)
from AM.utils.v1.v1 import (
    get_approving_bodies_screeners,
    get_hr_screeners,
)
from AM.tasks.v1 import (
    calculate_risk_task,
    get_construct_analysis_task,
    get_cosine_similarity_task,
    get_reports_comparison_task,
    get_vector_embedding_task,
    get_report_summary_task,
)
from PAM.utils import create_audit_log
from PAM.models import AMTaskRecord, AuditLogModel
from django.contrib.contenttypes.models import ContentType
from PROBITASAPI.redis import r
from PAM.idempotency import execute_idempotently
from AM.utils.v1.task_uploads import (
    cleanup_expired_uploads,
    enqueue_staged_task,
    stage_task_payload,
)
from PROBITASAPI.celery import app as celery_app
import json


def publish_dashboard_update():
    try:
        r.publish("dashboard_event", json.dumps({"event": "dashboard.updated"}))
    except Exception:
        pass


class AMTaskStatus(APIView):
    permission_classes = [IsAuthenticated]
    throttle_classes = [AMTaskPollBurstThrottle, AMTaskPollSustainedThrottle]

    def get(self, request, task_id):
        cleanup_expired_uploads()
        actor_type = ContentType.objects.get_for_model(request.user)
        task_record = AMTaskRecord.objects.filter(
            task_id=task_id,
            actor_type=actor_type,
            actor_id=str(request.user.pk),
        ).first()
        if task_record is None:
            return Response({"detail": "Task not found."}, status=status.HTTP_404_NOT_FOUND)

        now = timezone.now()
        if task_record.metadata_expires_at <= now:
            return Response({"detail": "Task metadata has expired."}, status=status.HTTP_410_GONE)

        response = {"task_id": str(task_record.task_id)}
        result = AsyncResult(str(task_record.task_id), app=celery_app)
        backend_state = result.state
        if backend_state == states.SUCCESS:
            response.update(status=AMTaskRecord.Status.SUCCEEDED, result=result.result)
            return Response(response, status=status.HTTP_200_OK)

        stale = (
            task_record.updated_at + timedelta(seconds=settings.AM_TEMP_UPLOAD_TTL_SECONDS)
            <= now
        )
        if (
            backend_state in {states.FAILURE, states.REVOKED}
            or task_record.status == AMTaskRecord.Status.FAILED
            or (stale and task_record.status != AMTaskRecord.Status.SUCCEEDED)
        ):
            response.update(status=AMTaskRecord.Status.FAILED, detail="The analysis task failed.")
            return Response(response, status=status.HTTP_200_OK)

        if task_record.status == AMTaskRecord.Status.SUCCEEDED and (
            not task_record.result_expires_at or task_record.result_expires_at <= now
        ):
            return Response({"detail": "The task result has expired."}, status=status.HTTP_410_GONE)

        # Celery's result backend is the source of truth for execution state.
        # The database row is submission/ownership metadata; its PROCESSING
        # label can lag the worker or Redis and must not make a PENDING task
        # appear to be running.
        if backend_state in {states.STARTED, states.RETRY}:
            response["status"] = AMTaskRecord.Status.PROCESSING
        elif backend_state == states.PENDING:
            response["status"] = AMTaskRecord.Status.QUEUED
        else:
            response["status"] = AMTaskRecord.Status.FAILED
            response["detail"] = f"The task backend returned an unrecognized state: {backend_state}."
            return Response(response, status=status.HTTP_502_BAD_GATEWAY)
        return Response(response, status=status.HTTP_202_ACCEPTED)


# AI Model Services
class ReportSummary(APIView):
    throttle_classes = [
        PrimaryBurstUserRateThrottle,
        PrimarySustainedUserRateThrottle
    ]
    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]
        
    def post(self, request):
        serializer = ReportSummarySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        data = serializer.validated_data

        def queue_task():
            payload_path, upload_directory = stage_task_payload(data)
            return enqueue_staged_task(
                get_report_summary_task,
                request.user,
                "am:report-summary",
                payload_path,
                upload_directory,
            )

        task_id, _ = execute_idempotently(
            request,
            "am:report-summary",
            data,
            queue_task,
        )
        publish_dashboard_update()
        return Response({"task_id": task_id, "status": "queued"}, status=status.HTTP_202_ACCEPTED)

class ConstructsAnalysis(APIView):
 
    throttle_classes = [
        PrimaryBurstUserRateThrottle,
        PrimarySustainedUserRateThrottle
    ]

    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = ConstructAnalysisSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        data = serializer.validated_data

        def queue_task():
            payload_path, upload_directory = stage_task_payload(data)
            return enqueue_staged_task(
                get_construct_analysis_task,
                request.user,
                "am:construct-analysis",
                payload_path,
                upload_directory,
            )

        task_id, _ = execute_idempotently(
            request,
            "am:construct-analysis",
            data,
            queue_task,
        )
        publish_dashboard_update()
        return Response({"task_id": task_id, "status": "queued"}, status=status.HTTP_202_ACCEPTED)

class ReportsVectorEmbedding(APIView):
  
    throttle_classes = [
        PrimaryBurstUserRateThrottle,
        PrimarySustainedUserRateThrottle
    ]

    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = ReportVectorEmbeddingSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        data = serializer.validated_data

        def queue_task():
            payload_path, upload_directory = stage_task_payload(data)
            return enqueue_staged_task(
                get_vector_embedding_task,
                request.user,
                "am:vector-embedding",
                payload_path,
                upload_directory,
            )

        task_id, _ = execute_idempotently(
            request,
            "am:vector-embedding",
            data,
            queue_task,
        )
        publish_dashboard_update()
        return Response({"task_id": task_id, "status": "queued"}, status=status.HTTP_202_ACCEPTED)

class ReportsComparison(APIView):
   
    throttle_classes = [
        PrimaryBurstUserRateThrottle,
        PrimarySustainedUserRateThrottle
    ]
    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = ReportsComparisonSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        data = serializer.validated_data

        def queue_task():
            payload_path, upload_directory = stage_task_payload(data)
            return enqueue_staged_task(
                get_reports_comparison_task,
                request.user,
                "am:report-comparison",
                payload_path,
                upload_directory,
            )

        task_id, _ = execute_idempotently(
            request,
            "am:report-comparison",
            data,
            queue_task,
        )
        publish_dashboard_update()
        return Response({"task_id": task_id, "status": "queued"}, status=status.HTTP_202_ACCEPTED)


# Complementary Services

class ConflictofInterestScreening(APIView):
   
    throttle_classes = [
        SecondarySustainedThrottle,
        SecondaryBurstThrottle
    ]

    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = ConflictofInterestScreeningSerializer(
            data=request.data
        )
        serializer.is_valid(raise_exception=True)

        operation = serializer.validated_data['screening_type']

        if operation == 'hr':
            result = get_hr_screeners(
                serializer.validated_data['screener_ids'],
                serializer.validated_data['reporter_ids'],
                serializer.validated_data['subject_ids'],
            )

            create_audit_log(
                actor_type=ContentType.objects.get_for_model(request.user),
                actor_id=request.user.id,
                action=AuditLogModel.AuditAction.SCREEN_HR_CONFLICT,
                status=AuditLogModel.AuditStatus.SUCCESS
            )
            publish_dashboard_update()

        elif operation == 'approving_bodies':
            result = get_approving_bodies_screeners(
                serializer.validated_data['subject_ids'],
                serializer.validated_data['screener_ids']
            )

            create_audit_log(
                actor_type=ContentType.objects.get_for_model(request.user),
                actor_id=request.user.id,
                action=AuditLogModel.AuditAction.SCREEN_APPROVING_BODIES_CONFLICT,
                status=AuditLogModel.AuditStatus.SUCCESS
            )
            publish_dashboard_update()

        else:
            return Response(
                {"detail": "Invalid screening type."},
                status=status.HTTP_400_BAD_REQUEST
            )

      

        return Response({"screeners": result}, status=status.HTTP_200_OK)

class CalculateRisks(APIView):
   
    throttle_classes = [
        PrimaryBurstUserRateThrottle,
        PrimarySustainedUserRateThrottle
    ]

    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = CalculateRiskSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        risk_task = calculate_risk_task.apply_async(args=(
            serializer.validated_data['project_participants'],
            serializer.validated_data['project_name'],
            serializer.validated_data['project_start_date'],
        ))
        try:
            project_risk = risk_task.get()
        finally:
            risk_task.forget()
        create_audit_log(
            actor_type=ContentType.objects.get_for_model(request.user),
            actor_id=request.user.id,
            action=AuditLogModel.AuditAction.CALCULATE_RISK,
            status=AuditLogModel.AuditStatus.SUCCESS
        )
        publish_dashboard_update()
        return Response(
            project_risk,
            status=status.HTTP_200_OK
        )

class VectorsComparison(APIView):
   
    throttle_classes = [
        SecondarySustainedThrottle,
        SecondaryBurstThrottle
    ]

    def get_permissions(self):
        if self.request.method in ["GET", "DELETE", "PUT", "PATCH"]:
            permission_classes = [IsAuthenticated, IsAPIAdmin]
        else:
            permission_classes = [IsAuthenticated]

        return [permission() for permission in permission_classes]

    def post(self, request):
        serializer = VectorsComparisonSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        data = serializer.validated_data

        def queue_task():
            payload_path, upload_directory = stage_task_payload(data)
            return enqueue_staged_task(
                get_cosine_similarity_task,
                request.user,
                "am:vector-comparison",
                payload_path,
                upload_directory,
            )

        task_id, _ = execute_idempotently(
            request,
            "am:vector-comparison",
            data,
            queue_task,
        )
        publish_dashboard_update()
        return Response({"task_id": task_id, "status": "queued"}, status=status.HTTP_202_ACCEPTED)
