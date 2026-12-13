import unittest
from io import StringIO

import numpy as np
import pandas as pd

from evaluation import rank_transactions, review_metrics
from transactions import (
    DAY, ID, SIX_HOURS, TARGET, TIME, ULB_COMPONENTS,
    chronological_splits, fit_preprocessing, read_transactions, transform,
)


class WorkflowTests(unittest.TestCase):
    def test_budget_is_applied_per_day_with_stable_ties(self):
        frame = pd.DataFrame({ID: [20, 19, 21, 22, 23], DAY: [1, 1, 1, 2, 3],
                              TARGET: [0, 1, 1, 1, 0]})
        ranked = rank_transactions(frame, [0.8, 0.8, 0.7, 0.3, 0.2])
        self.assertEqual(ranked[ID].tolist(), [19, 20, 21, 22, 23])
        result = review_metrics(ranked, 1)
        self.assertEqual(result["reviews"], 3)
        self.assertEqual(result["fraud_caught"], 2)
        self.assertAlmostEqual(result["recall_at_budget"], 2 / 3)

    def test_training_days_and_vocabulary_do_not_include_future_rows(self):
        days = np.repeat(np.arange(10), 12)
        source = pd.DataFrame({ID: np.arange(120), TIME: days * 86_400, "TransactionAmt": days,
                               "ProductCD": np.where(days < 6, "seen", "future"),
                               TARGET: np.tile([0, 1], 60)})
        frame = read_transactions(StringIO(source.to_csv(index=False)), labeled=True)
        splits = chronological_splits(frame)
        for first, second in (("train", "validation"), ("validation", "test")):
            self.assertLess(splits[first][DAY].max(), splits[second][DAY].min())
        schema = fit_preprocessing(splits["train"])
        self.assertEqual(schema["categories"]["ProductCD"], {"seen": 2})
        self.assertEqual(schema["numeric"]["TransactionAmt"]["median"], 2.5)
        _, inputs = transform(splits["test"], schema)
        self.assertTrue((inputs["category_0"] == 1).all())

    def test_upload_ignores_labels_and_rejects_duplicate_ids(self):
        header = "TransactionID,TransactionDT,TransactionAmt,isFraud\n"
        upload = header + "8,0,1,1\n"
        frame = read_transactions(StringIO(upload), features=["TransactionAmt"])
        self.assertNotIn(TARGET, frame)
        with self.assertRaisesRegex(ValueError, "unique"):
            read_transactions(StringIO(upload + "8,1,2,0\n"), features=["TransactionAmt"])

    def test_ulb_deduplicates_labeled_rows_and_ranks_in_six_hour_windows(self):
        data = pd.DataFrame({"Time": [0, 0, SIX_HOURS], "Amount": [10, 10, 20],
                             "Class": [0, 0, 1], **{name: [0, 0, 1] for name in ULB_COMPONENTS}})
        csv = data.to_csv(index=False)
        training = read_transactions(StringIO(csv), labeled=True, layout="ulb")
        self.assertEqual(training[DAY].tolist(), [0, 1])
        self.assertEqual(training[TARGET].tolist(), [0, 1])
        schema = fit_preprocessing(training)
        self.assertEqual(len(schema["numeric"]), 29)
        upload = read_transactions(StringIO(csv), layout="ulb")
        self.assertEqual(upload[ID].tolist(), [1, 2, 3])
        self.assertNotIn(TARGET, upload)
