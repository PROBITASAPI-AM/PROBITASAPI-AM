import unittest
from AM.utils.v1.supplementaries import get_approving_bodies_screeners, get_hr_screeners

from AM.utils.v1.risk_components import (
    OBSERVATION_THRESHOLDS,
    get_construct_mean,
    get_observation_sufficiency,
    get_position_amplifier,
)

from AM.utils.v1.supplementaries import (
    check_assessment_participation, 
    get_approving_bodies_screeners, 
    get_hr_screeners,
)

class SupplementariesTests(unittest.TestCase):
    def test_two_of_three_staff_is_sufficient(self):
        required = check_assessment_participation(
            ["hr-1", "hr-2", "hr-3"],
            ["hr-1", "hr-2"],
            {"hr-1": "assessment 1", "hr-2": "assessment 2"},
        )
        self.assertEqual(required, 2)

    def test_threshold_rounds_up(self):
        required = check_assessment_participation(
            ["hr-1", "hr-2", "hr-3", "hr-4"],
            ["hr-1", "hr-2", "hr-3"],
            {"hr-1": "a", "hr-2": "b", "hr-3": "c"},
        )
        self.assertEqual(required, 3)

    def test_insufficient_distinct_assessments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 2"):
            check_assessment_participation(
                ["hr-1", "hr-2", "hr-3"],
                ["hr-1"],
                {"hr-1": "assessment 1"},
            )

    def test_duplicate_validator_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            check_assessment_participation(
                ["hr-1", "hr-2", "hr-3"],
                ["hr-1", "hr-1"],
                {"hr-1": "assessment 1"},
            )

    def test_duplicate_population_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_assessment_participation(
                ["hr-1", "hr-1", "hr-2"],
                ["hr-1", "hr-2"],
                {"hr-1": "a", "hr-2": "b"},
            )

    def test_validator_must_belong_to_population(self):
        with self.assertRaisesRegex(ValueError, "belong"):
            check_assessment_participation(
                ["hr-1", "hr-2", "hr-3"],
                ["hr-1", "hr-4"],
                {"hr-1": "a", "hr-4": "b"},
            )

    def test_assessment_ids_must_match_submitted_validators(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check_assessment_participation(
                ["hr-1", "hr-2", "hr-3"],
                ["hr-1", "hr-2"],
                {"hr-1": "a"},
            )

    def test_hr_screening_excludes_reporter_and_subject(self):
        selected = get_hr_screeners(
            ["hr-1", "hr-2", "hr-3", "hr-4"],
            ["hr-1"],
            ["hr-2"],
        )
        self.assertEqual(len(selected), 2)
        self.assertTrue(set(selected).issubset({"hr-3", "hr-4"}))

    def test_approving_body_screening_excludes_subject(self):
        selected = get_approving_bodies_screeners(
            ["member-1"],
            ["member-1", "member-2", "member-3", "member-4"],
        )
        self.assertEqual(len(selected), 2)
        self.assertTrue(set(selected).issubset({"member-2", "member-3", "member-4"}))

    def test_duplicate_screener_ids_are_not_selected_twice(self):
        selected = get_approving_bodies_screeners(
            [], ["member-1", "member-1", "member-2"]
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(set(selected)), 2)

class RiskComponentTests(unittest.TestCase):
    def test_construct_mean_uses_required_formula(self):
        result = get_construct_mean(
            narcissism_mean=0.4,
            sadism_mean=0.2,
            psychopathy_mean=0.6,
            machiavellianism_mean=0.8,
        )
        self.assertAlmostEqual(result, (0.4 + 0.2 + 1.10 * 0.6 + 0.8) / 4)

    def test_construct_mean_is_not_capped(self):
        result = get_construct_mean(1.0, 1.0, 1.0, 1.0)
        self.assertAlmostEqual(result, 1.025)

    def test_position_amplifier_is_numeric(self):
        amplifier = get_position_amplifier(
            "EXECUTIVE_AUTHORITY",
            {"EXECUTIVE_AUTHORITY": "1.2"},
        )
        self.assertEqual(amplifier, 1.2)

    def test_existing_observation_thresholds_are_preserved(self):
        self.assertEqual(
            OBSERVATION_THRESHOLDS,
            (("INSUFFICIENT", 1), ("LIMITED", 3), ("PRELIMINARY", 6), ("MODERATE", 10), ("EXTENSIVE", 15)),
        )
        self.assertEqual(get_observation_sufficiency(1), "INSUFFICIENT")
        self.assertEqual(get_observation_sufficiency(5), "LIMITED")
        self.assertEqual(get_observation_sufficiency(6), "PRELIMINARY")
        self.assertEqual(get_observation_sufficiency(10), "MODERATE")
        self.assertEqual(get_observation_sufficiency(15), "EXTENSIVE")

    def test_zero_reports_remain_unclassified(self):
        self.assertIsNone(get_observation_sufficiency(0))

    def test_negative_report_count_is_rejected(self):
        with self.assertRaises(ValueError):
            get_observation_sufficiency(-1)

class AIModelsServicesTests(unittest.TestCase):

    if __name__ == "__main__":
        unittest.main()
