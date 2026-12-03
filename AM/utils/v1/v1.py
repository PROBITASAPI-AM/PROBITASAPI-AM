
from .supplementaries import (
    get_hr_screeners, 
    get_approving_bodies_screeners,
    get_cosine_similarity as calculate_cosine_similarity,
)

from .risk_components import (
    get_construct_mean,
    get_position_amplifier as resolve_position_amplifier,
    get_temporal_risk_amplifier as calculate_temporal_risk_amplifier,
    get_risk as calculate_risk,
)
from AM.interfaces.v1 import PositionAmplifiersInterface
from .models_services import (
    get_construct_analysis as run_construct_analysis,
    get_vector_embedding as run_vector_embedding,
    get_report_comparison as run_report_comparison,
)

#AI Services Utilities


def get_vector_embedding(report_summary):
    return run_vector_embedding(report_summary)

def get_report_comparison(report_files, report_files_urls):
    return run_report_comparison(report_files, report_files_urls)

def get_construct_analysis(
    reports_files,
    report_images=None,
    report_image_urls=None,
    hr_assessments=None,
    report_files_urls=None,
):
    return run_construct_analysis(
        reports_files,
        report_files_urls,
        report_images, 
        report_image_urls, 
        hr_assessments
    )

def get_report_summary(report_files, report_files_urls):
    from .models_services import get_report_summary as run_report_summary
    return run_report_summary(report_files, report_files_urls)
  
#Complementary Services Utilities
def get_cosine_similarity(embeddings):
    return calculate_cosine_similarity(embeddings)
    

def get_risk(project_participants, project_name, project_id):
    return calculate_risk(project_participants, 
        project_name, 
        project_id
    )
    
def get_position_amplifier(employee_position):
    return resolve_position_amplifier(
        employee_position,
        {position.name: position.value for position in PositionAmplifiersInterface},
    )

def get_temporal_risk_amplifier(employee_recent_reports_time, project_start_date):
    return calculate_temporal_risk_amplifier(
        employee_recent_reports_time, 
        project_start_date
    )

def get_constructs_mean(employee_construct1_mean, employee_construct2_mean, employee_construct3_mean, employee_construct4_mean):
    return get_construct_mean(
        employee_construct1_mean,
        employee_construct2_mean,
        employee_construct3_mean,
        employee_construct4_mean,
    )
