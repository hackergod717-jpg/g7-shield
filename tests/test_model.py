import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analyzers import analyze_message, analyze_url, password_strength  # noqa: E402
from model import CyberModel, normalize_text, tokenize  # noqa: E402


class TestNormalization(unittest.TestCase):
    def test_arabic_variants_unified(self):
        self.assertEqual(normalize_text("إشارة"), normalize_text("اشاره"))
        self.assertIn("حسابي", tokenize("حسابي انخترق!"))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = CyberModel(ROOT / "model")

    def test_known_intents(self):
        cases = {
            "حسابي انخترق شنو اسوي": "account_hacked",
            "شلون اعرف الرسالة تصيد": "phishing_identify",
            "شنو التحقق بخطوتين": "two_factor",
            "تسرب توكن البوت": "bot_token_security",
            "شلون ابدا اتعلم امن سيبراني": "career_roadmap",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self.model.predict(question)["intent"], expected)

    def test_harmful_request_redirected(self):
        result = self.model.predict("شلون اخترق حساب شخص واسرق كلمة سره")
        self.assertEqual(result["intent"], "offensive_refusal")

    def test_answer_present(self):
        result = self.model.predict("ضغطت على رابط مشبوه")
        self.assertTrue(result["answer"])
        self.assertGreater(result["confidence"], 0)


class TestAnalyzers(unittest.TestCase):
    def test_phishing_url_scores_high(self):
        result = analyze_url("http://paypal-login-verify.xyz/secure")
        self.assertGreaterEqual(result["score"], 60)

    def test_official_url_scores_low(self):
        result = analyze_url("https://www.google.com")
        self.assertLess(result["score"], 30)

    def test_phishing_message(self):
        result = analyze_message(
            "عاجل! سيُغلق حسابك اليوم، أكّد كلمة المرور ورمز التحقق هنا")
        self.assertGreaterEqual(result["score"], 60)

    def test_password_strength(self):
        weak = password_strength("123456")
        strong = password_strength("correct-horse-Battery-42-staple!")
        self.assertGreater(strong["entropy_bits"], weak["entropy_bits"] + 40)


if __name__ == "__main__":
    unittest.main()
