  
from rest_framework import serializers
from AM.interfaces.v1 import PositionAmplifiersInterface
from AM.utils.v1.supplementaries import check_assessment_participation

# AI Model Services Serializers
class ConstructAnalysisSerializer(serializers.Serializer):
    report_files = serializers.ListField(
        child=serializers.FileField(
            required=False
        ),
        required=False
    )
    report_files_urls = serializers.ListField(
        child=serializers.URLField(),
        required=False
    )

    report_images = serializers.ListField(
        child=serializers.ImageField(allow_empty_file=False),
        required=False
    )

    report_image_urls = serializers.ListField(
        child=serializers.URLField(),
        required=False
    )

    hr_staff_ids = serializers.ListField(
        child=serializers.CharField(max_length=255),
        required=True,
    )

    submitted_validator_ids = serializers.ListField(
        child=serializers.CharField(max_length=255),
        required=True,
    )

    hr_assessments = serializers.DictField(
        child=serializers.CharField(
            max_length=5000,
            allow_blank=True,
        ),
        required=True,
        
    )

    def validate(self, attrs):
        if not attrs.get("report_files") and not attrs.get("report_files_urls"):
            raise serializers.ValidationError(
                "Provide report_files or report_files_urls."
            )
        try:
            check_assessment_participation(
                attrs["hr_staff_ids"],
                attrs["submitted_validator_ids"],
                attrs["hr_assessments"],
            )
        except ValueError as exc:
            raise serializers.ValidationError({"hr_assessments": str(exc)})
        return attrs

class ReportVectorEmbeddingSerializer(serializers.Serializer):
    report_summary = serializers.CharField()


class ReportSummarySerializer(serializers.Serializer):
    report_files = serializers.ListField(
        child=serializers.FileField(
            required=False
        ),
        required=False
    )
    report_files_urls = serializers.ListField(
        child=serializers.URLField(),
        required=False
    )

    def validate(self, attrs):
        if not attrs.get("report_files") and not attrs.get("report_files_urls"):
            raise serializers.ValidationError(
                "Provide report_files or report_files_urls."
            )
        return attrs


class ReportsComparisonSerializer(serializers.Serializer):
    report_files = serializers.DictField(
        child = serializers.FileField(allow_empty_file=False),
        required=False
    )
    report_files_urls = serializers.DictField(
        child=serializers.URLField(),
        required=False
    )

    def validate(self, attrs):
        if not attrs.get("report_files") and not attrs.get("report_files_urls"):
            raise serializers.ValidationError(
                "Provide report_files or report_files_urls."
            )
        return attrs
    


# Complementary Services Serializers
class EmployeeDataSerializer(serializers.Serializer):
    employee_id = serializers.CharField()
    employee_construct1_average = serializers.FloatField(min_value=0.0000, max_value=1.0000)
    employee_construct2_average = serializers.FloatField(min_value=0.0000, max_value=1.0000)
    employee_construct3_average = serializers.FloatField(min_value=0.0000, max_value=1.0000)
    employee_construct4_average = serializers.FloatField(min_value=0.0000, max_value=1.0000)
    employee_total_reports = serializers.IntegerField(min_value=0)
    employee_tenure = serializers.DateField()
    employee_position = serializers.ChoiceField(
        choices = [position.name for position in PositionAmplifiersInterface]
    )
    employee_recent_report_dates = serializers.ListField(
        child = serializers.DateField()
    )

    def validate_employee_tenure(self, value):
        from datetime import date
        if value >= date.today():
            raise serializers.ValidationError("Employee tenure must be a date before today.")
        return value

class ConflictofInterestScreeningSerializer(serializers.Serializer):
    screening_type = serializers.ChoiceField(
        choices=("hr", "approving_bodies"),
    )

    reporter_ids = serializers.ListField(
        child=serializers.CharField(max_length=255),
        required=False,
    )

    subject_ids = serializers.ListField(
        child=serializers.CharField(
            max_length=255,
            required=True,
        ),
    )
    screener_ids = serializers.ListField(
        child=serializers.CharField(
            max_length=255,
            required=True,
        ),
    )

    def validate(self, attrs):
        if attrs["screening_type"] == "hr" and "reporter_ids" not in attrs:
            raise serializers.ValidationError({"reporter_ids": "This field is required for HR screening."})
        return attrs

class CalculateRiskSerializer(serializers.Serializer):
    project_name = serializers.CharField(max_length=255,  required=True,)
    project_start_date = serializers.DateField(required=True)
    project_participants = serializers.DictField(child = EmployeeDataSerializer(many=True))

class VectorsComparisonSerializer(serializers.Serializer):
    reports_vector = serializers.DictField(
        child=serializers.ListField(
            child=serializers.FloatField()
        ),
        required=True,
    )




