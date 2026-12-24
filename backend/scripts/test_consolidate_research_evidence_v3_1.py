"""Offline tests; synthetic fixtures only, never the user's data or model."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from . import consolidate_research_evidence_v3_1 as c


def test_fixture():
    # Small artificial metric set: TN=6 FP=2 FN=1 TP=1, 10 stays.
    m={"true_negatives":6,"false_positives":2,"false_negatives":1,"true_positives":1,
       "accuracy":.7,"recall":.5,"specificity":.75,"precision":1/3,
       "negative_predictive_value":6/7,"f1_score":2/5,"f2_score":5/11,
       "balanced_accuracy":.625,"observed_mortality_rate":.2,"alert_rate":.3,
       "mean_probability":.25,"calibration_mean_error":.05,
       "expected_calibration_error_10_equal_width_bins":.05,
       "roc_auc":.7,"average_precision":.4,"brier_score":.15}
    return {"test_stays":10,"test_mortality_cases":2,"test_nonmortality_cases":8,"test_patients":9,
            "metrics":m,"calibration_bins":[{"stays":10,"mean_predicted_probability":.25,
                                            "observed_mortality_fraction":.2}],
            "confidence_intervals":{"recall":{"ci95_percentile":[.2,.8],"valid_replicates":1000}},
            "bootstrap_reps":1000,"classifier_hyperparameters":{"n_estimators":200}}


def claim(claims,violating,assessable=0):
    return {"parsed_claims":claims,"violating_claims":violating,"assessable_drafts":assessable,
            "claim_violation_rate":violating/claims if claims else None,
            "strict_evidence_traceability_rate":(claims-violating)/claims if claims else None,
            "known_citation_rate":1.0 if claims else None,
            "explicit_contradiction_rate":0.0 if claims else None,
            "missing_field_claim_rate":violating/claims if claims else None,
            "raw_required_coverage_micro":.8 if claims else None,
            "supported_required_coverage_micro":.4 if claims else None}


def arm(issued,good,ca,ic,coverage,time):
    return {"cases":100,"issued":issued,"compliant_deliveries":good,
            "noncompliant_deliveries":issued-good,"non_delivery_count":100-issued,
            "issued_rate":issued/100,"compliant_delivery_rate":good/100,
            "noncompliant_delivery_rate":(issued-good)/100,"non_delivery_rate":(100-issued)/100,
            "compliant_delivery_rate_ci95_wilson":[max(0,good/100-.05),min(1,good/100+.05)],
            "candidate_metrics":ca,"issued_claim_metrics":ic,
            "effective_supported_coverage_all_cases":coverage,"mean_seconds":time}


def study_fixture():
    # Artificial claim-level example matching the study contract, not actual outputs.
    initial=claim(200,150,97)
    final=claim(200,2,98)
    arms={c.ARMS[0]:arm(97,0,initial,initial,.2,15),
          c.ARMS[1]:arm(0,0,copy.deepcopy(initial),claim(0,0),0,15.01),
          c.ARMS[2]:arm(79,79,final,claim(180,0,79),.79,39)}
    def diff(v):
        return {"difference_b_minus_a":v,"ci95_paired_percentile":[v-.04,v+.04]}
    comp={"compliant_delivery":diff(.79),
          "effective_supported_coverage":diff(.79),"seconds":diff(23.99),
          "candidate_claim_violation_rate":diff(.01-.75),
          "candidate_strict_traceability":diff(.99-.25),
          "issued_claim_violation_rate_descriptive":{"difference_b_minus_a":None,"ci95_paired_percentile":None},
          "issued_strict_traceability_descriptive":{"difference_b_minus_a":None,"ci95_paired_percentile":None},
          "compliant_delivery_mcnemar":{"improved":79,"worsened":0,"exact_two_sided_p":2/2**79}}
    key="verification_only__vs__verification_correction"
    return {"sample_size":100,"corrected":79,"explicit_abstention_count":21,"initial_verified":0,
            "outcomes":{"corrected":79,"abstained":21},
            "analysis":{"arms":arms,"primary_comparison":key,"paired_comparisons":{key:comp}}}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.a=c.Auditor(self.root)

    def pinned(self, name, data):
        p=self.root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_verified_metadata_and_matching_sidecar(self):
        h=self.pinned("x.json",b'{"status":"completed"}')
        self.pinned("x.sha256",(h+"\n").encode())
        self.assertEqual(self.a.metadata("x",h,"test"),{"status":"completed"})
        self.assertEqual(len(self.a.index),2)

    def test_tampering_even_if_sidecar_changed(self):
        h=self.pinned("x.json",b'{}')
        changed=self.pinned("x.json",b'{"changed":true}')
        self.pinned("x.sha256",changed.encode())
        with self.assertRaisesRegex(c.AuditError,"SHA256 mismatch"):
            self.a.metadata("x",h,"test")

    def test_missing_or_wrong_sidecar(self):
        h=self.pinned("x.json",b'{}')
        with self.assertRaises(c.AuditError): self.a.metadata("x",h,"test")
        self.pinned("x.sha256",b'bad')
        with self.assertRaisesRegex(c.AuditError,"Sidecar mismatch"): self.a.metadata("x",h,"test")

    def test_path_escape(self):
        for p in ("../x","/x","C:/x","a/../b","a\\b","a//b"):
            with self.subTest(p=p),self.assertRaises(c.AuditError): c.clean_relative(p)

    def test_artifact_children_and_tamper(self):
        h=self.pinned("dir/table.csv",b"metric,value\nrecall,.5\n")
        self.a.children("dir",{"table.csv":h},"fixture")
        (self.root/"dir/table.csv").write_text("changed")
        with self.assertRaises(c.AuditError): self.a.children("dir",{"table.csv":h},"fixture")

    def test_confusion_matrix_crosscheck(self):
        m=test_fixture()
        c.check_test(m)
        m["metrics"]["recall"]=.9
        with self.assertRaisesRegex(c.AuditError,"metrics disagree"): c.check_test(m)

    def test_calibration_crosscheck(self):
        m=test_fixture()
        m["calibration_bins"][0]["stays"]=9
        with self.assertRaisesRegex(c.AuditError,"bin totals"): c.check_test(m)

    def test_same_initial_draft_requirement(self):
        n=study_fixture()
        c.check_study(n)
        n["analysis"]["arms"][c.ARMS[1]]["candidate_metrics"]["known_citation_rate"]=.5
        with self.assertRaisesRegex(c.AuditError,"matched draft"): c.check_study(n)

    def test_undefined_issued_rate(self):
        n=study_fixture()
        n["analysis"]["arms"][c.ARMS[1]]["issued_claim_metrics"]["claim_violation_rate"]=0
        with self.assertRaisesRegex(c.AuditError,"must be null"): c.check_study(n)

    def test_paired_mcnemar(self):
        n=study_fixture()
        c.primary_comparison(n)["compliant_delivery_mcnemar"]["exact_two_sided_p"]=.05
        with self.assertRaisesRegex(c.AuditError,"McNemar"): c.check_study(n)

    def test_audit_blocks_missing_originals(self):
        with self.assertRaises(c.AuditError): c.audit(self.root)
        self.assertFalse((self.root/c.OUTPUT).exists())

    def test_end_to_end_report_build_and_no_overwrite(self):
        # All generated output is artificial. Stub PNG bytes are used only
        # for the previously verified figure-copy branch; live plots generated
        # by the previously delivered aggregate plotting helper.
        n=study_fixture(); m=test_fixture()
        d={"mortality":m,"neuro":n,"validation":{"recall":.55},
           "robustness":{"evidence_rows":368},
           "db":{"overall_aggregate":{"pairs":12,"maximum_probability_difference":0.0}},
           "agent":{"comparison_summary":[{"configuration":"synthetic","valid_scenarios":7}]},
           "protocol":{"python_version":"synthetic","packages":{},"ollama_version":"synthetic",
                       "model_name":"synthetic","model_digest":"synthetic","draft_options":{},
                       "ruleset_version":"synthetic","maximum_correction_calls":2}}
        paths={c.ML:("roc_curve.png","precision_recall_curve.png","confusion_matrix.png","calibration_plot.png"),
               c.AG:("functional_coverage.png","workflow_latency.png","stage_ablation.png")}
        for folder,names in paths.items():
            for name in names:
                rel=folder+"/"+name
                h=self.pinned(rel,b"synthetic fixture: not a real figure")
                self.a.verify(rel,h,"synthetic figure")
        c.build(self.root,self.a,d)
        out=self.root/c.OUTPUT
        manifest=json.loads((out/"evidence_manifest.json").read_text())
        self.assertEqual(manifest["status"],"completed")
        for name,h in manifest["artifact_sha256"].items(): self.assertEqual(c.sha(out/name),h)
        self.assertEqual(len(list((out/"figures").glob("*.png"))),11)
        self.assertFalse((out/"BUILD_INCOMPLETE.txt").exists())
        with self.assertRaisesRegex(c.AuditError,"already exists"): c.build(self.root,self.a,d)


if __name__=="__main__":
    unittest.main(verbosity=2)
