import unittest
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import train


class Tests(unittest.TestCase):
    def test_train_only_imputation_and_unknown(self):
        fit = pd.DataFrame({"total_bedrooms":[1., 3., np.nan], "ocean_proximity":["B","A","A"]})
        schema = train.fit_schema(fit)
        holdout = pd.DataFrame({"total_bedrooms":[np.nan, 1000.], "ocean_proximity":["Z","B"]})
        result = train.transform(holdout, schema)
        self.assertEqual(schema["ocean_categories"], ["A", "B"])
        self.assertEqual(result.iloc[0].tolist(), [2., 0.])
        self.assertEqual(result.iloc[1].tolist(), [1000., 1.])

    def test_rank_deficient(self):
        x = np.array([[1.,1.],[2.,2.],[3.,3.]])
        np.testing.assert_allclose(train.fit_ols(x, np.array([2.,4.,6.])), [1.,1.])

    def test_holdout_parity(self):
        a, b = train_test_split(train.load_data(), test_size=.2, random_state=42)
        m, _, output = train.train_model(diagnostics=True)
        self.assertEqual(m["bedroom_median"], a.total_bedrooms.median())
        self.assertEqual((m["train_count"], m["test_count"]), (16512, 4128))
        ref = LinearRegression().fit(train.transform(a, m), a[train.TARGET_COL])
        np.testing.assert_allclose(train.predict(b, m), output, atol=1e-6)
        np.testing.assert_allclose(output, ref.predict(train.transform(b, m)), atol=1e-5)
        self.assertAlmostEqual(m["metrics"]["test_rmse"], 70059.19, places=2)

    def test_invalid_training_schema(self):
        with self.assertRaises(ValueError):
            train.fit_schema(pd.DataFrame({"total_bedrooms":[1], "ocean_proximity":[None]}))
