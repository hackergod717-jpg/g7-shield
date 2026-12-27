"""Heuristic security analyzers that complement the trained model.

These are transparent rule-based checks (not ML): URL risk, phishing
message risk, and password strength. They explain every flag they raise.
"""
from __future__ import annotations

import math
import re
from urllib.parse import urlparse

_BRANDS = ["paypal", "apple", "google", "microsoft", "amazon", "facebook",
           "instagram", "whatsapp", "telegram", "netflix", "binance",
           "roblox", "tiktok", "snapchat"]
_SUSPICIOUS_TLDS = {"zip", "mov", "top", "xyz", "click", "loan", "work",
                    "support", "online", "site", "live", "buzz", "gq", "tk", "ml"}
_URGENCY = ["عاجل", "فورا", "فوراً", "اليوم", "سيغلق", "سيُغلق", "ايقاف",
            "إيقاف", "تحذير اخير", "urgent", "immediately", "suspended",
            "verify now", "act now", "expire"]
_CREDENTIAL_ASK = ["كلمة المرور", "كلمة السر", "رمز التحقق", "الكود",
                   "password", "otp", "verification code", "pin",
                   "بيانات البطاقة", "رقم البطاقة", "cvv"]
_PRIZE = ["فزت", "جائزة", "هدية مجانية", "ربحت", "winner", "prize", "free gift"]


def _level(score: int) -> str:
    if score >= 60:
        return "خطر عالٍ 🔴"
    if score >= 30:
        return "مشبوه 🟠"
    if score >= 10:
        return "حذر 🟡"
    return "يبدو طبيعياً 🟢"


def analyze_url(raw: str) -> dict:
    raw = (raw or "").strip()
    candidate = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else "https://" + raw
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    flags: list[str] = []
    score = 0
    if not host or "." not in host:
        return {"score": 100, "level": _level(100), "host": host,
                "flags": ["الرابط غير صالح أو بدون نطاق واضح."]}
    if parsed.scheme != "https":
        score += 20
        flags.append("لا يستخدم HTTPS، فالاتصال غير مشفر.")
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        score += 30
        flags.append("النطاق عنوان IP رقمي بدل اسم معروف.")
    if "@" in candidate.split("/")[2] if "://" in candidate else False:
        score += 30
        flags.append("يحتوي علامة @ التي تخفي الوجهة الحقيقية.")
    if "xn--" in host:
        score += 25
        flags.append("نطاق Punycode قد يقلّد حروف مواقع معروفة بصرياً.")
    tld = host.rsplit(".", 1)[-1]
    if tld in _SUSPICIOUS_TLDS:
        score += 15
        flags.append(f"امتداد النطاق (.{tld}) شائع بمواقع الاحتيال.")
    if host.count("-") >= 3:
        score += 10
        flags.append("شرطات كثيرة بالنطاق، نمط شائع بالمواقع المزيفة.")
    if len(host) > 30:
        score += 10
        flags.append("النطاق طويل بشكل غير معتاد.")
    if host.count(".") >= 4:
        score += 10
        flags.append("نطاقات فرعية كثيرة قد تخفي النطاق الحقيقي.")
    for brand in _BRANDS:
        if brand in host and not re.search(rf"(^|\.){brand}\.(com|net|org|io|co)(\.|$)", host):
            score += 35
            flags.append(f"يذكر اسم «{brand}» لكنه ليس نطاقها الرسمي.")
            break
    if re.search(r"(login|verify|secure|account|update|confirm|signin)", candidate, re.I):
        score += 10
        flags.append("يحتوي كلمات تسجيل دخول/تحقق شائعة بصفحات التصيّد.")
    score = min(score, 100)
    if not flags:
        flags.append("لا علامات خطر واضحة، لكن هذا لا يضمن الأمان؛ تأكد من النطاق حرفياً.")
    return {"score": score, "level": _level(score), "host": host, "flags": flags}


def analyze_message(text: str) -> dict:
    text = text or ""
    lowered = text.lower()
    flags: list[str] = []
    score = 0
    if any(w in lowered for w in _URGENCY):
        score += 25
        flags.append("لغة استعجال أو تهديد تدفعك للتصرف دون تفكير.")
    if any(w in lowered for w in _CREDENTIAL_ASK):
        score += 35
        flags.append("يطلب كلمة مرور أو رمز تحقق أو بيانات بطاقة؛ الجهات الحقيقية لا تطلبها.")
    if any(w in lowered for w in _PRIZE):
        score += 20
        flags.append("وعد بجائزة أو هدية، طُعم احتيالي كلاسيكي.")
    urls = re.findall(r"https?://[^\s]+|www\.[^\s]+", text)
    if urls:
        worst = max(analyze_url(u)["score"] for u in urls)
        if worst >= 30:
            score += 25
            flags.append("يحتوي رابطاً مشبوهاً حسب فحص الروابط.")
        else:
            score += 5
            flags.append("يحتوي رابطاً؛ تحقق من وجهته قبل الضغط.")
    if re.search(r"\b\d{4,8}\b", text) and any(w in lowered for w in _CREDENTIAL_ASK):
        score += 10
        flags.append("يذكر رمزاً رقمياً بسياق طلب بيانات.")
    score = min(score, 100)
    if not flags:
        flags.append("لا علامات تصيّد واضحة، لكن تحقق دائماً من هوية المرسل بقناة ثانية.")
    return {"score": score, "level": _level(score), "flags": flags}


def password_strength(password: str) -> dict:
    """Estimate strength locally. Callers must never send/store the password."""
    password = password or ""
    pool = 0
    if re.search(r"[a-z]", password):
        pool += 26
    if re.search(r"[A-Z]", password):
        pool += 26
    if re.search(r"[0-9]", password):
        pool += 10
    if re.search(r"[^a-zA-Z0-9]", password):
        pool += 33
    entropy = len(password) * math.log2(pool) if pool else 0.0
    penalties: list[str] = []
    lowered = password.lower()
    common = ["password", "123456", "qwerty", "admin", "letmein", "iloveyou",
              "football", "monkey", "dragon", "123123", "111111", "abc123"]
    if any(c in lowered for c in common):
        entropy -= 30
        penalties.append("يحتوي نمطاً شائعاً بقوائم كلمات المرور المسربة.")
    if re.search(r"(.)\1{2,}", password):
        entropy -= 10
        penalties.append("تكرار نفس الحرف يضعفها.")
    if re.search(r"(012|123|234|345|456|567|678|789|abc|bcd|cde)", lowered):
        entropy -= 10
        penalties.append("تسلسل متوقع بالأحرف أو الأرقام.")
    if len(password) < 12:
        penalties.append("أقصر من 12 حرفاً؛ الطول أهم عامل.")
    entropy = max(entropy, 0.0)
    if entropy >= 80:
        level = "قوية جداً 🟢"
    elif entropy >= 60:
        level = "قوية 🟢"
    elif entropy >= 40:
        level = "متوسطة 🟡"
    elif entropy >= 25:
        level = "ضعيفة 🟠"
    else:
        level = "ضعيفة جداً 🔴"
    return {"entropy_bits": round(entropy, 1), "level": level,
            "length": len(password), "notes": penalties or ["لا أنماط ضعيفة واضحة."]}
