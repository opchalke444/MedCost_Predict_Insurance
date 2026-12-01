"""Automated unit and UI integration tests for MedCostPredict."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import app as mc_app  # noqa: E402


class TestMedCostPredictHelpers(unittest.TestCase):
    """Unit tests for BMI, INR formatting, validation, inference, SHAP, and conformal intervals."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = joblib.load(mc_app.MODEL_PATH)
        cls.shap_artifacts = mc_app.load_shap_artifacts(str(mc_app.SHAP_ARTIFACTS_PATH))
        cls.conformal_meta = mc_app.load_conformal_metadata(str(mc_app.CONFORMAL_META_PATH))

    def test_format_inr(self) -> None:
        self.assertEqual(mc_app.format_inr(500000, decimals=0), "₹5,00,000")
        self.assertEqual(mc_app.format_inr(11950.99, decimals=2), "₹11,950.99")
        self.assertEqual(mc_app.format_inr(2000000, decimals=0), "₹20,00,000")
        self.assertEqual(mc_app.format_inr(-450.5, decimals=2), "-₹450.50")

    def test_calculate_bmi_and_categories(self) -> None:
        bmi = mc_app.calculate_bmi(165.5, 35.0)
        self.assertAlmostEqual(bmi, 12.7782, places=3)
        self.assertEqual(mc_app.bmi_category(12.78)[0], "Underweight")
        self.assertEqual(mc_app.bmi_category(22.0)[0], "Normal")
        self.assertEqual(mc_app.bmi_category(27.0)[0], "Overweight")
        self.assertEqual(mc_app.bmi_category(32.0)[0], "Obese")

        with self.assertRaises(ValueError):
            mc_app.calculate_bmi(0.0, 65.0)
        with self.assertRaises(ValueError):
            mc_app.calculate_bmi(170.0, 0.0)

    def test_validation_errors_and_warnings(self) -> None:
        errors, _ = mc_app.validate_inputs(
            age=35,
            gender="Male",
            height_cm=0.0,
            weight_kg=-5.0,
            diabetes="No",
            blood_pressure="No",
            heart_disease="No",
            asthma="No",
            smoking="No",
            alcohol_consumption="No",
            previous_surgeries=-1,
            sum_insured=500000,
            policy_term=4,
        )
        self.assertGreaterEqual(len(errors), 4)

        errs_warn, warns = mc_app.validate_inputs(
            age=82,
            gender="Other",
            height_cm=135.0,
            weight_kg=125.0,
            diabetes="No",
            blood_pressure="No",
            heart_disease="No",
            asthma="No",
            smoking="No",
            alcohol_consumption="No",
            previous_surgeries=4,
            sum_insured=500000,
            policy_term=5,
        )
        self.assertEqual(errs_warn, [])
        self.assertEqual(len(warns), 4)

    def test_prediction_consistency_shap_and_conformal(self) -> None:
        df_row, bmi_val = mc_app.build_input_dataframe(
            age=65,
            gender="Female",
            height_cm=165.5,
            weight_kg=35.0,
            diabetes="Yes",
            blood_pressure="No",
            heart_disease="No",
            asthma="No",
            smoking="No",
            alcohol_consumption="No",
            previous_surgeries=1,
            sum_insured=500000,
            policy_term=3,
        )
        self.assertEqual(list(df_row.columns), mc_app.FEATURE_COLUMNS)
        self.assertAlmostEqual(bmi_val, 12.78, places=2)
        pred = mc_app.predict_premium(self.pipeline, df_row)
        self.assertAlmostEqual(pred, 11950.99, places=2)

        terms = mc_app.predict_across_terms(self.pipeline, df_row)
        self.assertEqual(sorted(terms.keys()), [2, 3, 5, 10])
        self.assertTrue(all(v > 0 for v in terms.values()))

        covs = mc_app.predict_across_coverage(self.pipeline, df_row)
        self.assertEqual(sorted(covs.keys()), mc_app.SUM_INSURED_OPTIONS)

        # Exact additive SHAP reconstruction: E[f(X)] + sum(phi_i) == f(x)
        shap_res = mc_app.compute_shap_contributions(self.pipeline, self.shap_artifacts, df_row)
        self.assertIsNotNone(shap_res)
        expected_val, contribs = shap_res
        reconstructed = expected_val + sum(c[2] for c in contribs)
        self.assertAlmostEqual(reconstructed, pred, places=2)

        # Split conformal interval check
        self.assertIsNotNone(self.conformal_meta)
        low, high = mc_app.compute_conformal_interval(pred, float(self.conformal_meta["q_90"]))
        self.assertLess(low, pred)
        self.assertGreater(high, pred)


class TestMedCostPredictUI(unittest.TestCase):
    """Headless Streamlit AppTest verification for all 5 tabs and prediction flow."""

    def test_initial_load_and_prediction_flow(self) -> None:
        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 0)
        self.assertEqual(at.number_input[0].value, 0)
        self.assertEqual(at.number_input[1].value, 0.0)
        self.assertEqual(at.number_input[2].value, 0.0)
        self.assertEqual(at.number_input[3].value, 0)

        init_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("MedCostPredict", init_md)
        self.assertIn("data:image/png;base64,", init_md)
        self.assertNotIn("Quick-Try Sample Profiles", init_md)
        self.assertNotIn("Pick a sample profile", init_md)
        self.assertNotIn("No Login", init_md)
        self.assertEqual(len(at.caption), 0)
        self.assertTrue(any("Model Estimate Notice" in info.value for info in at.info))
        self.assertTrue(any("5,000 Indian health-insurance records" in info.value for info in at.info))

        # Verify all 5 analytical tabs exist
        tab_labels = [t.label for t in at.tabs]
        self.assertEqual(
            tab_labels[:5],
            [
                "1. Premium Prediction",
                "2. Model Performance",
                "3. Model Explainability (SHAP)",
                "4. Dataset Analysis (EDA)",
                "5. Prediction Reliability",
            ],
        )

        # Fill test profile and submit
        at.number_input[0].set_value(65)
        at.number_input[1].set_value(165.5)
        at.number_input[2].set_value(35.0)
        at.number_input[3].set_value(1)

        bg = at.get("button_group")
        bg[0].set_value("Female")
        bg[1].set_value("Yes")
        bg[2].set_value("No")
        bg[3].set_value("No")
        bg[4].set_value("No")
        bg[5].set_value("No")
        bg[6].set_value("No")
        bg[7].set_value(500000)
        bg[8].set_value(3)

        estimate_btn = [b for b in at.button if "Estimate" in b.label][0]
        estimate_btn.click()
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        sub_md = "\n".join(m.value for m in at.markdown)
        self.assertIn("₹11,950.99", sub_md)
        self.assertIn("90% Conformal Interval:", sub_md)
        self.assertIn("12.78 kg/m²", sub_md)
        self.assertIn("Baseline <b>E[f(X)]", sub_md)
        self.assertIn("3-Year Term · Selected", sub_md)
        self.assertIn("₹20,00,000 (₹20L)", sub_md)

    def test_missing_model_error_message(self) -> None:
        script = (APP_DIR / "app.py").read_text(encoding="utf-8").replace(
            'MODEL_PATH = PROJECT_ROOT / "models" / "best_health_insurance_model.joblib"',
            'MODEL_PATH = Path("models/missing_model.joblib")',
        )
        at_err = AppTest.from_string(script, default_timeout=15)
        at_err.run()
        self.assertFalse(at_err.exception)
        self.assertEqual(len(at_err.error), 1)
        self.assertIn("Model file not found", at_err.error[0].value)


if __name__ == "__main__":
    unittest.main()
