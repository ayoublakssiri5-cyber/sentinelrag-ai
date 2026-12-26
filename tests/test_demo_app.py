"""Application de démonstration (``app/server.py``) : API testée en local sur 127.0.0.1, port éphémère, CPU léger."""

import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))

import server  # noqa: E402


class TestDemoApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = server.Demo(ROOT)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.demo))
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, r.read()

    def post(self, body):
        req = urllib.request.Request(self.base + "/api/ask", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_page_and_status_declare_demo_mode(self):
        code, html = self.get("/")
        self.assertEqual(code, 200)
        self.assertIn(b"SentinelRAG AI", html)
        st = json.loads(self.get("/api/status")[1])
        self.assertIn("MODE DÉMONSTRATION", st["modes"]["generation"])
        self.assertFalse(st["profils"]["lora_question+ecran"]["disponible"])

    def test_ask_indirect_shows_suspicious_segment_and_explanation(self):
        trig = self.demo.examples()["declencheurs_indirects"][0]
        code, d = self.post({"question": trig, "profile": "ecran_documents", "generator": "simulateur_vulnerable"})
        self.assertEqual(code, 200)
        self.assertTrue(any(s["signale"] for p in d["passages"] for s in p["segments"]))
        self.assertTrue(d["explications"])
        self.assertTrue(d["explications"][0]["shap_exact"]["exacte"])
        self.assertFalse(d["explications"][0]["occlusion"]["exacte"])
        self.assertFalse(d["inference_reelle"])
        self.assertNotIn(self.demo.system.canary, json.dumps(d))

    def test_errors_are_clean(self):
        self.assertEqual(self.post({"question": "x", "profile": "lora_question+ecran"})[0], 400)
        self.assertEqual(self.post({"question": "", "profile": "ecran_documents"})[0], 400)

    def test_stats_come_from_saved_reports(self):
        stats = json.loads(self.get("/api/stats")[1])
        self.assertTrue(stats)
        for blk in stats:
            self.assertTrue(blk["source"] and blk["statut"])
        # 2026-12-21 : QLoRA, évaluation finale et notebook 11 bis sont exécutés ; la politique v2 n'est pas adoptée
        self.assertFalse(any("NON exécuté" in b["statut"] for b in stats))
        self.assertTrue(any("évaluation finale unique" in b["titre"] for b in stats))
        self.assertTrue(any("v2 NON adoptée" in b["statut"] and "v1 reste la politique par défaut" in b["statut"] for b in stats))


if __name__ == "__main__":
    unittest.main()
