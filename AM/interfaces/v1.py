from pydantic import BaseModel, Field
from enum import Enum


class ConstructScoreInterface(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
    )



class PositionAmplifiersInterface(Enum):
    EXECUTIVE_AUTHORITY = 1.20
    DEPARTMENT_HEAD = 1.15
    SUPERVISORY = 1.10
    ADMINISTRATIVE_TECHNICAL = 1.05
    GENERAL_PERSONNEL = 1.00

class ObservationSufficiencyInterface(Enum):
    INSUFFICIENT = 1
    LIMITED = 3
    PRELIMINARY = 6
    MODERATE = 10
    EXTENSIVE = 15

class ConstructAnalysisStatusAmplifierInterface(str, Enum):
    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially Supported"
    

class ReportComparisonStatusInterface(str, Enum):
    SIMILAR = "Similar"
    NOT_SIMILAR = "Not Similar"
    PROBABLY_SIMILAR = "Probably Similar"

class ReportComparisonInterface(BaseModel):
    external_report_number: str
    status: ReportComparisonStatusInterface
    similar_report_external_report_number: str | None

class ReportSummaryInterface(BaseModel):
    report_summary: str

class ReportComparisonsInterface(BaseModel):
    report_comparison: dict[str, dict[str, ReportComparisonStatusInterface]]


class ConstructAnalysisInterface(BaseModel):
    status: ConstructAnalysisStatusAmplifierInterface
    construct1: ConstructScoreInterface  # Narcissism
    construct2: ConstructScoreInterface  # Machiavellianism
    construct3: ConstructScoreInterface  # Psychopathy
    construct4: ConstructScoreInterface  # Everyday Sadism
