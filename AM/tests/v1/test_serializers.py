from django.test import TestCase
from django.core.files.uploadedfile import SimpleUploadedFile
from AM.serializers.v1 import ConstructAnalysisSerializer, ConflictofInterestScreeningSerializer

class ConstructAnalysisSerializerTests(TestCase):
    def payload(self, validators, assessments):
        return {
            "report_files": [SimpleUploadedFile("report.pdf", b"pdf")],
            "hr_staff_ids": ["hr-1", "hr-2", "hr-3"],
            "submitted_validator_ids": validators,
            "hr_assessments": assessments,
        }

    def test_accepts_two_thirds_of_full_hr_population(self):
        serializer = ConstructAnalysisSerializer(data=self.payload(
            ["hr-1", "hr-2"], {"hr-1": "assessment 1", "hr-2": "assessment 2"}
        ))
        self.assertTrue(serializer.is_valid(), serializer.errors)

    def test_rejects_insufficient_distinct_validators(self):
        serializer = ConstructAnalysisSerializer(data=self.payload(
            ["hr-1"], {"hr-1": "assessment 1"}
        ))
        self.assertFalse(serializer.is_valid())
        self.assertIn("at least 2", str(serializer.errors))

    def test_rejects_duplicate_validator_ids(self):
        serializer = ConstructAnalysisSerializer(data=self.payload(
            ["hr-1", "hr-1"], {"hr-1": "assessment 1"}
        ))
        self.assertFalse(serializer.is_valid())
        self.assertIn("distinct", str(serializer.errors))


class ConflictScreeningSerializerTests(TestCase):
    def test_requires_operation_and_screening_inputs(self):
        serializer = ConflictofInterestScreeningSerializer(data={
            "screening_type": "hr",
            "reporter_ids": ["reporter-1"],
            "subject_ids": ["subject-1"],
            "screener_ids": ["hr-1", "hr-2"],
        })
        self.assertTrue(serializer.is_valid(), serializer.errors)

    def test_rejects_unknown_operation(self):
        serializer = ConflictofInterestScreeningSerializer(data={
            "screening_type": "unknown",
            "subject_ids": [],
            "screener_ids": [],
        })
        self.assertFalse(serializer.is_valid())
