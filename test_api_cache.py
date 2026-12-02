"""Unit tests for fail-open Redis caching on /api/v1/analyze."""
import unittest
from unittest.mock import patch

import app as gistprobe_app


class _FakeRedis:
    def __init__(self):
        self.store = {}
        self.last_ex = None

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        self.last_ex = ex


class _BrokenRedis:
    def get(self, key):
        raise ConnectionError("Redis unreachable")

    def set(self, key, value, ex=None):
        raise ConnectionError("Redis unreachable")


SAMPLE_RESULT = {
    "url": "https://example.com/article",
    "total_items": 12,
    "processing_time_sec": 1.25,
    "human_time_mins": 1.0,
    "takeaways": ["Key takeaway 1", "Key takeaway 2"],
    "cluster_counts": {"0": 7, "1": 5},
    "metrics": {"optimal_k": 2, "silhouette_score": 0.42},
    "avg_subjectivity": 0.35,
}


class TestAnalyzeRedisCache(unittest.TestCase):
    def setUp(self):
        self.client = gistprobe_app.app.test_client()

    def test_bypass_when_redis_not_configured(self):
        with (
            patch.object(gistprobe_app, "redis_client", None),
            patch.object(gistprobe_app, "_cleanup_old_results"),
            patch.object(gistprobe_app, "_process_url", return_value=SAMPLE_RESULT) as mock_process,
        ):
            res = self.client.post("/api/v1/analyze", json={"url": "https://example.com/article"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("X-Cache"), "BYPASS")
            self.assertFalse(res.get_json()["cached"])
            mock_process.assert_called_once_with("https://example.com/article", cache_result=False)

    def test_cache_miss_then_hit(self):
        fake_redis = _FakeRedis()
        with (
            patch.object(gistprobe_app, "redis_client", fake_redis),
            patch.object(gistprobe_app, "_cleanup_old_results"),
            patch.object(gistprobe_app, "_process_url", return_value=SAMPLE_RESULT) as mock_process,
        ):
            first = self.client.post("/api/v1/analyze", json={"url": "https://example.com/article"})
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.headers.get("X-Cache"), "MISS")
            self.assertFalse(first.get_json()["cached"])
            self.assertEqual(fake_redis.last_ex, gistprobe_app.ANALYZE_CACHE_TTL_SECONDS)

            second = self.client.post("/api/v1/analyze", json={"url": "https://example.com/article"})
            self.assertEqual(second.status_code, 200)
            self.assertEqual(second.headers.get("X-Cache"), "HIT")
            self.assertTrue(second.get_json()["cached"])
            self.assertEqual(second.get_json()["total_items"], 12)
            mock_process.assert_called_once()

    def test_fail_open_when_redis_errors(self):
        with (
            patch.object(gistprobe_app, "redis_client", _BrokenRedis()),
            patch.object(gistprobe_app, "_cleanup_old_results"),
            patch.object(gistprobe_app, "_process_url", return_value=SAMPLE_RESULT) as mock_process,
        ):
            res = self.client.post("/api/v1/analyze", json={"url": "https://example.com/article"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("X-Cache"), "MISS")
            self.assertFalse(res.get_json()["cached"])
            mock_process.assert_called_once()


if __name__ == "__main__":
    unittest.main()
