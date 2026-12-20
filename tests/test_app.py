import unittest

from app import MODEL, app
from predictor import probabilities


class ExamTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.scores = dict(math="95", reading="70", writing="78")

    def test_example(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Example prediction", response.data)
        self.assertIn(b"Group C", response.data)
        self.assertIn(b"40.0%", response.data)

    def test_prediction(self):
        response = self.client.post("/", data=self.scores)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"<h2>Group E</h2>", response.data)
        self.assertIn(b"41.6%", response.data)

    def test_invalid_inputs(self):
        for value in ["", "-1", "101", "1.5", "nan", "1e2", "<script>"]:
            with self.subTest(value=value):
                response = self.client.post("/", data={**self.scores, "math": value})
                self.assertEqual(response.status_code, 400)
                self.assertIn(b"Check your scores", response.data)
                self.assertNotIn(b"<script>", response.data)
        self.assertEqual(self.client.post("/", data={"math": "20"}).status_code, 400)

    def test_endpoints_inclusive(self):
        for value in ("0", "100"):
            response = self.client.post("/", data=dict.fromkeys(self.scores, value))
            self.assertEqual(response.status_code, 200)

    def test_distribution(self):
        for scores in ([0, 0, 0], [100, 100, 100], [85, 60, 55]):
            result = probabilities(MODEL, scores)
            self.assertEqual(list(result), [f"group {c}" for c in "ABCDE"])
            self.assertAlmostEqual(sum(result.values()), 1)
            self.assertTrue(all(0 <= p <= 1 for p in result.values()))

    def test_health(self):
        self.assertEqual(self.client.get("/health").json["status"], "ok")
