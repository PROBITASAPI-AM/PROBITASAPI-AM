from datetime import date, timedelta

OBSERVATION_THRESHOLDS = (
    ("INSUFFICIENT", 1),
    ("LIMITED", 3),
    ("PRELIMINARY", 6),
    ("MODERATE", 10),
    ("EXTENSIVE", 15),
)


def get_construct_mean(construct1_mean, construct2_mean, construct3_mean, construct4_mean):
    
    return (
        construct1_mean
        + construct2_mean
        + (1.10 * construct3_mean)
        + construct4_mean
    ) / 4


def get_position_amplifier(position_name, position_amplifiers):
    try:
        value = position_amplifiers[position_name]
    except KeyError as exc:
        raise ValueError(f"Unknown employee position: {position_name}") from exc
    return float(value)


def get_observation_sufficiency(report_count, thresholds=OBSERVATION_THRESHOLDS):
    if report_count < 0:
        raise ValueError("Validated report count cannot be negative.")

    attained = [name for name, threshold in thresholds if report_count >= threshold]
    return attained[-1] if attained else None

def get_temporal_risk_amplifier(employee_recent_reports_time, project_start_date):
    window_start = project_start_date - timedelta(days=28)
    weights = (1.10, 1.20, 1.30, 1.40)
    weighted_counts = []
    for week_index, weight in enumerate(weights):
        start = window_start + timedelta(days=7 * week_index)
        end = start + timedelta(days=6)
        count = sum(
            1 for report_time in employee_recent_reports_time
            if start <= report_time <= end
        )
        if count:
            weighted_counts.append((count * weight))
    return sum(weighted_counts) / len(weighted_counts) if weighted_counts else 0

def get_risk(project_participants, project_name, project_start_date):
    from .v1 import get_constructs_mean, get_position_amplifier

    participants_risk = {}
    sufficiency_distribution = {name: 0 for name, _ in OBSERVATION_THRESHOLDS}
    for participant_group in project_participants.values():
        for participant in participant_group:
            employee_id = participant["employee_id"]
            tenure_days = (date.today() - participant["employee_tenure"]).days
            if tenure_days <= 0:
                raise ValueError(f"Employee {employee_id} must have a tenure date before today.")

            constructs_mean = get_constructs_mean(
                participant["employee_construct1_average"],
                participant["employee_construct2_average"],
                participant["employee_construct3_average"],
                participant["employee_construct4_average"],
            )
            position_amplifier = get_position_amplifier(participant["employee_position"])
            temporal_risk = get_temporal_risk_amplifier(
                participant["employee_recent_report_dates"], project_start_date
            )
            observation = get_observation_sufficiency(participant["employee_total_reports"])
            if observation:
                sufficiency_distribution[observation] += 1

            weighted_risk = (
                60 * constructs_mean
                + 10 * (participant["employee_total_reports"] / tenure_days)
                + 10 * position_amplifier
                + 20 * temporal_risk
            ) / 100
            participants_risk[employee_id] = {
                "weighted_risk": weighted_risk,
                "observation_sufficiency_classification": observation,
            }

    risk_values = [item["weighted_risk"] for item in participants_risk.values()]
    return {
        "project_name": project_name,
        "project_risk": sum(risk_values) / len(risk_values) if risk_values else 0,
        "participants_risk": participants_risk,
        "observation_sufficiency_distribution": sufficiency_distribution,
    }



