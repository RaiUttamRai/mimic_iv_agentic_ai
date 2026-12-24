from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from . import config as c

from .evidence_retrieval import build_evidence_packet
from .llm_client import LocalLLMError, OllamaClient
from .schemas import EvidenceIntegrityError, strict_loads

SYNTHETIC_A = dict(zip(c.FEATURES, (80,65,95,16,98,85,1.2,.9,13.5,250,7.5)))
SYNTHETIC_B = dict(zip(c.FEATURES, (125,100,150,30,89,60,5.5,3.2,8.5,95,20.5)))


def direction(phi):
    return ("increases_prediction" if phi > 0 else "decreases_prediction" if phi < 0 else "no_change")


def fixture(features=None, p=0.7287023410905951):
    """Fabricated additive evidence with the actual V3.1 public report schema."""
    features = dict(SYNTHETIC_B if features is None else features)
    missing = [k for k in c.FEATURES if features[k] is None]
    warnings = []
    if missing:
        warnings.append({"code":"partial_missingness","features":missing})
    if set(c.VITALS) <= set(missing):
        warnings.append({"code":"all_vitals_missing"})
    if set(c.LABS) <= set(missing):
        warnings.append({"code":"all_labs_missing"})
    tails = []
    if features["lactate_mean"] is not None and features["lactate_mean"] > 8.66364:
        item = {"feature":"lactate_mean","value":features["lactate_mean"],
                "p01":.6,"p99":8.66364,"direction":"above_training_p99"}
        tails.append(item)
        warnings.append({"code":"above_training_p99:lactate_mean", **item})
    q = {**c.REFERENCE_IDENTITY, "status":"accepted_with_warning" if warnings else "accepted",
         "reference_verified":True,"input_mode":"manual","errors":[],"warnings":warnings,
         "warning_count":len(warnings),"feature_count":11,"missing_count":len(missing),
         "missing_features":missing,"observed_feature_count":11-len(missing),
         "observed_vital_feature_count":sum(features[k] is not None for k in c.VITALS),
         "observed_lab_feature_count":sum(features[k] is not None for k in c.LABS),
         "completeness_fraction":(11-len(missing))/11,
         "outside_training_range_features":tails,"outside_training_range_count":len(tails)}
    base = .10951432937679252
    grouped, details = [], []
    for k in c.FEATURES:
        numerical = p-base if k=="lactate_mean" else 0.0
        indicator = 0.0
        for name, component, phi in ((f"numeric__{k}","numerical",numerical),
                                      (f"numeric__missingindicator_{k}","missing_indicator",indicator)):
            details.append({"transformed_feature":name,"feature":k,"component":component,
                            "transformed_value":0.,"shap_value":phi,"contribution_pp":phi*100,
                            "direction":direction(phi),"is_missing":k in missing})
        total=numerical+indicator
        grouped.append({"feature":k,"value":features[k],"is_missing":k in missing,
                        "shap_value":total,"contribution_pp":total*100,"direction":direction(total),
                        "numerical_contribution":numerical,"missing_indicator_contribution":indicator})
    ex = {"status":"verified","method":"TreeSHAP","model_output":"positive_class_probability",
          "positive_class":1,"original_feature_count":11,"transformed_feature_count":22,
          "additivity_passed":True,"prediction_consistency_passed":True,"additivity_tolerance":c.ADD_TOL,
          "mortality_probability":p,"baseline_probability":base,"baseline_percentage":base*100,
          "reconstructed_probability":p,"additivity_error":0.,
          "grouped_contributions":grouped,"detailed_contributions":details}
    pred = {"mortality_probability":p,"mortality_percentage":round(p*100,2),
            "threshold":c.THRESHOLD,"threshold_percentage":c.THRESHOLD*100,
            "threshold_rule":c.MODEL_IDENTITY["threshold_rule"],"predicted_class":int(p>=c.THRESHOLD),
            "risk_status":"at_or_above_threshold" if p>=c.THRESHOLD else "below_threshold"}
    report = {"report_schema_version":"3.1.0","status":"complete","research_only":True,
              "input_mode":"manual","feature_values_status":"available",
              "patient_information":{"stay_id":None,"subject_id":None},
              "model_information":dict(c.MODEL_IDENTITY),"clinical_features":features,
              "mortality_assessment":pred,"data_quality":q,"explainability":ex,
              "validation":{"internal_evidence_consistency":"passed","reasoning_consistency":"passed",
               "prediction_performed_upstream":True,"prediction_recomputed_by_report_agent":False,
               "explainability_recomputed_by_report_agent":False},
              "reasoning":{"interpretation":"This should never be exported."},
              "generated_at":"synthetic"}
    return {"workflow_status":"complete","input_mode":"manual","final_report":report}


class EvidenceTests(unittest.TestCase):
    def test_complete(self):
        source=fixture()
        before=deepcopy(source)
        packet=build_evidence_packet(source)
        facts=packet.llm_payload()["facts"]
        self.assertEqual(len(facts),28)
        self.assertEqual(facts[0]["value"],source["final_report"]["mortality_assessment"]["mortality_probability"])
        self.assertEqual(facts[1]["value"],c.THRESHOLD)
        self.assertEqual(facts[2]["value"],1)
        self.assertEqual(len({f["evidence_id"] for f in facts}),len(facts))
        self.assertEqual(source,before)
        payload=json.dumps(packet.llm_payload())
        for excluded in ("stay_id","subject_id","mortality_target","model_sha256","This should never"):
            self.assertNotIn(excluded,payload)

    def test_missing_and_domain_warning(self):
        for features in ({**SYNTHETIC_A,"lactate_mean":None},
                         {**SYNTHETIC_B,**dict.fromkeys(c.VITALS)}):
            facts=build_evidence_packet(fixture(features)).llm_payload()["facts"]
            observed={f["feature"]:f for f in facts if f["kind"]=="feature_measurement"}
            self.assertTrue(all(observed[k]["value"] is None and observed[k]["is_missing"]
                                for k in features if features[k] is None))
            self.assertIn("partial_missingness",[f["value"] for f in facts if f["kind"]=="data_quality_warning"])

    def test_empirical_tail_warning(self):
        facts=build_evidence_packet(fixture({**SYNTHETIC_A,"lactate_mean":10})).llm_payload()["facts"]
        fact=next(f for f in facts if f["kind"]=="data_quality_warning")
        self.assertEqual(fact["value"],"above_training_p99:lactate_mean")
        self.assertEqual(fact["measurement_value"],10)

    def test_reordering_and_detachment(self):
        src=fixture()
        packet=build_evidence_packet(src)
        old=packet.sha256
        src["final_report"]["explainability"]["grouped_contributions"].reverse()
        src["final_report"]["explainability"]["detailed_contributions"].reverse()
        src["final_report"]["clinical_features"]=dict(reversed(list(src["final_report"]["clinical_features"].items())))
        self.assertEqual(build_evidence_packet(src).sha256,old)
        copy=packet.llm_payload()
        copy["facts"][0]["value"]=0
        self.assertNotEqual(packet.llm_payload()["facts"][0]["value"],0)

    def test_reject_faults(self):
        mutations = {
            "wrong_threshold": lambda r:r["mortality_assessment"].update(threshold=.185),
            "wrong_probability": lambda r:r["mortality_assessment"].update(mortality_probability=.9),
            "wrong_class": lambda r:r["mortality_assessment"].update(predicted_class=0),
            "wrong_model": lambda r:r["model_information"].update(model_sha256="0"*64),
            "wrong_reference": lambda r:r["data_quality"].update(reference_csv_sha256="0"*64),
            "missing_component": lambda r:r["explainability"]["detailed_contributions"].pop(),
            "wrong_shap": lambda r:r["explainability"]["grouped_contributions"][0].update(shap_value=.7),
            "duplicate_feature": lambda r:r["explainability"]["grouped_contributions"].append(r["explainability"]["grouped_contributions"][0]),
            "wrong_missing_flag": lambda r:r["explainability"]["grouped_contributions"][0].update(is_missing=True),
            "wrong_missing_count": lambda r:r["data_quality"].update(missing_count=1),
            "missing_quality_warning": lambda r:r["data_quality"].update(warnings=[{"code":"unknown"}],warning_count=1),
            "nonfinite": lambda r:r["clinical_features"].update(lactate_mean=float("inf")),
            "untrusted_status": lambda r:r.update(research_only=False),
            "fake_id": lambda r:r["patient_information"].update(subject_id=42),
            "database_mode": lambda r:r.update(input_mode="database"),
            "partial": lambda r:r.update(status="partial"),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                source=fixture()
                mutation(source["final_report"])
                with self.assertRaises(EvidenceIntegrityError):
                    build_evidence_packet(source)
        for bad in ({"workflow_status":"rejected"},{"workflow_status":"failed"},{"workflow_status":"partial"}):
            with self.assertRaises(EvidenceIntegrityError):
                build_evidence_packet(bad)

    def test_strict_json(self):
        for bad in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.assertRaises(ValueError):
                strict_loads(bad)


class TransportTests(unittest.TestCase):
    def test_model_digest(self):
        client=OllamaClient()
        with patch.object(client,"_request",return_value={"models":[{"name":c.OLLAMA_MODEL,"digest":c.OLLAMA_MODEL_DIGEST}]}):
            self.assertEqual(client.verify_model()["digest"],c.OLLAMA_MODEL_DIGEST)
        with patch.object(client,"_request",return_value={"models":[{"name":c.OLLAMA_MODEL,"digest":"changed"}]}):
            with self.assertRaises(LocalLLMError):
                client.verify_model()

    def test_generation_config(self):
        client=OllamaClient()
        with patch.object(client,"_request",return_value={"done":True,"done_reason":"stop","model":c.OLLAMA_MODEL,
                      "response":'{"model_status":"working"}',"total_duration":100}) as request:
            out=client.generate_json("Synthetic test")
            self.assertEqual(out.content,{"model_status":"working"})
            path,payload=request.call_args.args
            self.assertEqual(path,"/api/generate")
            self.assertEqual(payload["options"]["num_ctx"],4096)
            self.assertEqual(payload["options"]["seed"],42)
            self.assertEqual(payload["options"]["temperature"],0.)
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["format"],"json")

    def test_invalid_generation(self):
        client=OllamaClient()
        for bad in ('not json', '[]', '{"a":NaN}', '{"a":1,"a":2}'):
            with self.subTest(bad=bad), patch.object(client,"_request",return_value={
                     "done":True,"done_reason":"stop","model":c.OLLAMA_MODEL,"response":bad}):
                with self.assertRaises(LocalLLMError):
                    client.generate_json("Synthetic test")
        for bad in ({"done":False}, {"done_reason":"length"}, {"model":"other"}):
            with patch.object(client,"_request",return_value={"done":True,"done_reason":"stop","model":c.OLLAMA_MODEL,
                         "response":"{}",**bad}):
                with self.assertRaises(LocalLLMError):
                    client.generate_json("Synthetic test")

    def test_remote_endpoint_refused(self):
        with patch.object(c,"OLLAMA_BASE_URL","https://example.com"):
            with self.assertRaises(LocalLLMError):
                OllamaClient().verify_model()


if __name__=="__main__":
    unittest.main(verbosity=2)
