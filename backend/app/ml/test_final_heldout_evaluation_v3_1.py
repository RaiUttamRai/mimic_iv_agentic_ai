"""Synthetic metric and figure tests; no project model or data required."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from .final_heldout_evaluation_v3_1 import (metrics,THRESHOLD,calibration,
    cluster_bootstrap,make_figures,checked_predictions,EvaluationError,FEATURES)


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,0,0,1,1,1])
        self.p=np.array([.01,.04,.2,.05,.2,.8])

    def test_confusion_metrics(self):
        m=metrics(self.y,self.p)
        self.assertEqual([m[k] for k in ("true_negatives","false_positives","false_negatives","true_positives")],[2,1,1,2])
        self.assertAlmostEqual(m["recall"],2/3)
        self.assertAlmostEqual(m["precision"],2/3)
        self.assertAlmostEqual(m["f2_score"],2/3)
        self.assertAlmostEqual(m["brier_score"],np.mean((self.p-self.y)**2))

    def test_threshold_equality(self):
        p=np.array([THRESHOLD,np.nextafter(THRESHOLD,0),np.nextafter(THRESHOLD,1)])
        m=metrics(np.array([1,0,0]),p)
        self.assertEqual((m["true_positives"],m["true_negatives"],m["false_positives"]),(1,1,1))

    def test_calibration_edges(self):
        y=np.array([0,1,0,1]);p=np.array([0.,1.,.1,.7])
        rows,ece=calibration(y,p)
        self.assertEqual(sum(r["stays"] for r in rows),4)
        self.assertEqual(rows[0]["stays"],1)
        self.assertEqual(rows[-1]["stays"],1)
        self.assertGreaterEqual(ece,0)

    def test_invalid_probability_and_targets(self):
        for y,p in ((self.y,np.array([.1,1.1,.1,.1,.1,.1])),
                    (np.array([0,2,0,1,1,1]),self.p),
                    (self.y,np.array([.1,np.nan,.1,.1,.1,.1]))):
            with self.subTest(y=y):
                with self.assertRaises(EvaluationError): metrics(y,p)

    def test_patient_cluster_bootstrap(self):
        subjects=np.array([1,1,2,3,3,4])
        ci=cluster_bootstrap(self.y,self.p,subjects,reps=25)
        self.assertEqual(ci,cluster_bootstrap(self.y,self.p,subjects,reps=25))
        self.assertEqual(ci["brier_score"]["valid_replicates"],25)
        self.assertGreater(ci["roc_auc"]["valid_replicates"],0)

    def test_empty_predicted_positive(self):
        m=metrics(self.y,np.zeros(len(self.y)))
        self.assertIsNone(m["precision"])
        self.assertEqual(m["recall"],0)

    def test_figure_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);m=metrics(self.y,self.p);rows,_=calibration(self.y,self.p)
            make_figures(path,self.y,self.p,m,rows)
            self.assertEqual(len(list(path.glob("*.png"))),4)
            self.assertTrue(all(p.stat().st_size>1000 for p in path.glob("*.png")))

    def test_batch_prediction_shape(self):
        class Fake:
            feature_names_in_=FEATURES
            classes_=[0,1]
            def predict_proba(self,X): return np.array([[.8,.2],[.1,.9]])
        self.assertEqual(checked_predictions(Fake(),[1,2]).tolist(),[.2,.9])
        with self.assertRaises(EvaluationError): checked_predictions(Fake(),[1])

if __name__=="__main__":
    unittest.main(verbosity=2)
