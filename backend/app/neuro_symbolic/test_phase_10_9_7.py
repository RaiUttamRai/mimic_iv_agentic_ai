"""Offline protocol, independent scoring and paired analysis tests.

Fabricated fixtures only. No model, Ollama, DB or held-out feature access.
"""
from copy import deepcopy
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock,patch

from . import config as c
from .evidence_retrieval import build_evidence_packet
from .schemas import canonical_json
from .test_phase_10_9_2 import fixture,SYNTHETIC_A,SYNTHETIC_B
from .test_phase_10_9_4 import fixture_claims,make_draft
from .test_phase_10_9_5 import response
from .correction_agent import BoundedCorrectionAgent,CorrectionAttempt
from .neural_agent import NeuralGenerationAgent
from .verification_agent import verify_draft
from .neuro_symbolic_graph import NeuroSymbolicResult
from .neuro_symbolic_report import render_verified_report
from .study_protocol import sample_testing,write_new,StudyError
from .study_scoring import score_draft,verify_scorer_agreement,required_ids
from .study_metrics import (Arm,ARMS,matched_arms,summarize_arm,summarize_study,
                            paired_difference,exact_mcnemar)

class StudyTests(unittest.TestCase):
    def setUp(self):
        self.packet=build_evidence_packet(fixture())
        self.claims=fixture_claims(self.packet)

    def attempt(self,claims):
        draft=make_draft(self.packet,claims)
        return CorrectionAttempt(0,None,draft,verify_draft(self.packet,draft))

    def test_sampling_only_distinct_testing_patients(self):
        m={1:(100,"training"),2:(200,"validation"),3:(300,"testing"),
           4:(300,"testing"),5:(400,"testing"),6:(500,"testing")}
        first=sample_testing(m,3)
        self.assertEqual(first,sample_testing(dict(reversed(list(m.items()))),3))
        self.assertEqual({s for _,s in first},{300,400,500})
        self.assertEqual(len({s for _,s in first}),3)
        self.assertTrue(all(m[stay]==(s,"testing") for stay,s in first))
        with self.assertRaises(StudyError): sample_testing(m,4)

    def test_freeze_write_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"protocol.json"
            write_new(p,b"first")
            with self.assertRaises(FileExistsError): write_new(p,b"second")
            self.assertEqual(p.read_bytes(),b"first")

    def test_independent_valid_claims(self):
        row=self.attempt(self.claims)
        score=verify_scorer_agreement(self.packet,row)
        self.assertTrue(score.complete)
        self.assertEqual(score.violating,0)
        self.assertEqual(score.supported,len(self.claims))

    def test_independent_missing_metadata_vs_contradiction(self):
        claims=deepcopy(self.claims)
        del claims[0]["unit"]
        claims[1]["value"]=.2
        score=verify_scorer_agreement(self.packet,self.attempt(claims))
        self.assertEqual(score.violating,2)
        self.assertEqual(score.contradictory,1)
        self.assertEqual(score.missing_field_claims,1)
        self.assertEqual(score.known_citations,12)
        self.assertFalse(score.complete)

    def test_independent_duplicate_and_unknown(self):
        claims=deepcopy(self.claims)
        claims += [dict(claims[0]),{"evidence_id":"unknown","kind":"diagnosis","value":"x"}]
        score=verify_scorer_agreement(self.packet,self.attempt(claims))
        self.assertEqual(score.violating,3)
        self.assertEqual(score.supported,13)
        self.assertEqual(score.known_citations,13)
        self.assertEqual(score.contradictory,0)

    def test_independent_unrequested_fact_and_coverage(self):
        ids=set(required_ids(self.packet.llm_payload()["facts"]))
        fact=next(f for f in self.packet.llm_payload()["facts"] if f["evidence_id"] not in ids)
        extra={k:v for k,v in fact.items() if k in {"evidence_id","kind","value","feature","unit","direction","is_missing"}}
        s=verify_scorer_agreement(self.packet,self.attempt(self.claims+[extra]))
        self.assertEqual(s.violating,1)
        self.assertEqual(s.compliant_required,12)
        self.assertFalse(s.complete)

    def test_omissions_not_claim_violations(self):
        s=verify_scorer_agreement(self.packet,self.attempt(self.claims[:3]))
        self.assertEqual(s.violating,0)
        self.assertEqual(s.compliant_required,3)
        self.assertFalse(s.complete)

    def test_missing_null_and_warnings_parity(self):
        packet=build_evidence_packet(fixture({**SYNTHETIC_A,"lactate_mean":None}))
        claims=fixture_claims(packet)
        source=make_draft(packet,claims)
        self.assertTrue(verify_scorer_agreement(packet,CorrectionAttempt(0,None,source,verify_draft(packet,source))).complete)
        next(cl for cl in claims if cl["kind"]=="feature_measurement" and cl["feature"]=="lactate_mean")["value"]=0
        source=make_draft(packet,claims)
        score=verify_scorer_agreement(packet,CorrectionAttempt(0,None,source,verify_draft(packet,source)))
        self.assertEqual(score.contradictory,1)

    def test_malformed_and_empty_distinct(self):
        draft=make_draft(self.packet,raw='{"claims":[{"x":1}]}')
        self.assertIsNone(score_draft(self.packet,draft))
        score=verify_scorer_agreement(self.packet,self.attempt([]))
        self.assertEqual(score.claims,0)
        self.assertFalse(score.complete)

    def test_scorer_disagreement_stops(self):
        row=self.attempt(self.claims)
        a=row.audit.to_dict()
        a["violating_claim_count"]=1
        modified=replace(row,audit=type(row.audit)(canonical_json(a)))
        with self.assertRaises(ValueError):
            verify_scorer_agreement(self.packet,modified)

    def test_undefined_claim_rates_and_non_delivery(self):
        info=summarize_arm([Arm(None,False,1),Arm(None,False,2)])
        self.assertIsNone(info["issued_claim_metrics"]["claim_violation_rate"])
        self.assertEqual(info["non_delivery_rate"],1)
        self.assertEqual(info["effective_supported_coverage_all_cases"],0)
        self.assertEqual(info["unassessable_candidate_count"],2)

    def test_paired_bootstrap_and_exact_test(self):
        a=[0,0,0,0]
        b=[1,1,1,1]
        info=paired_difference(a,b)
        self.assertEqual(info["difference_b_minus_a"],1)
        self.assertEqual(info["ci95_paired_percentile"],[1,1])
        self.assertEqual(exact_mcnemar(a,b)["exact_two_sided_p"],.125)
        self.assertEqual(exact_mcnemar(a,a)["exact_two_sided_p"],1)

    def test_matched_arms_actual_mocked_correction(self):
        # Generate one mock initial draft, then one corrected draft.
        transport=Mock()
        transport.verify_model.return_value={"model":c.OLLAMA_MODEL,"digest":c.OLLAMA_MODEL_DIGEST}
        transport.version.return_value="fixture"
        bad=deepcopy(self.claims)
        del bad[0]["unit"]
        transport.generate_raw.side_effect=[response(bad),response(self.claims)]
        with patch("app.neuro_symbolic.neural_agent.verify_cloud_disabled_log",return_value=True),patch(
                "app.neuro_symbolic.correction_agent.verify_cloud_disabled_log",return_value=True):
            neural=NeuralGenerationAgent(transport)
            initial=neural.generate(self.packet)
            out=BoundedCorrectionAgent(neural).correct(self.packet,initial)
        self.assertEqual(out.status,"corrected")
        report=render_verified_report(self.packet,out.attempts,"corrected")
        result=NeuroSymbolicResult("corrected","revision_passed",(),(),1,self.packet,initial,out.attempts,report)
        arms=matched_arms(result)
        self.assertIs(arms[ARMS[0]].candidate,arms[ARMS[1]].candidate)
        self.assertTrue(arms[ARMS[0]].delivered)
        self.assertFalse(arms[ARMS[0]].compliant_delivery)
        self.assertFalse(arms[ARMS[1]].delivered)
        self.assertTrue(arms[ARMS[2]].compliant_delivery)
        self.assertEqual(transport.generate_raw.call_count,2)
        analysis=summarize_study([arms])
        self.assertEqual(analysis["arms"][ARMS[2]]["compliant_delivery_rate"],1)
        self.assertIsNone(analysis["arms"][ARMS[1]]["issued_claim_metrics"]["claim_violation_rate"])

    def test_missing_all_study_artifacts_are_counted(self):
        result=NeuroSymbolicResult("abstained","evidence_retrieval_failed")
        rows=matched_arms(result)
        for arm in ARMS:
            self.assertIsNone(rows[arm].candidate)
            self.assertFalse(rows[arm].delivered)

if __name__=="__main__":
    unittest.main(verbosity=2)
