/* G7 Shield AI — browser inference + analyzers.
   Port of src/model.py and src/analyzers.py. Runs fully on-device. */
(function (global) {
  "use strict";

  var CHAR_MAP = {"أ":"ا","إ":"ا","آ":"ا","ٱ":"ا","ة":"ه","ى":"ي","ؤ":"و","ئ":"ي","ۀ":"ه","ے":"ي"};

  function normalizeText(text) {
    return (text || "").toLowerCase().trim()
      .replace(/[ً-ٰٟـ]/g, "")
      .replace(/[أإآٱةىؤئۀے]/g, function (c) { return CHAR_MAP[c] || c; });
  }

  function tokenize(text) {
    return normalizeText(text).match(/[a-z0-9_]+|[؀-ۿ]+/g) || [];
  }

  function featurize(text) {
    var tokens = tokenize(text), feats = [], i, j, n, padded;
    for (i = 0; i < tokens.length; i++) feats.push("w:" + tokens[i]);
    for (i = 0; i + 1 < tokens.length; i++) feats.push("w:" + tokens[i] + " " + tokens[i + 1]);
    for (i = 0; i < tokens.length; i++) {
      padded = " " + tokens[i] + " ";
      for (n = 3; n <= 4; n++)
        for (j = 0; j + n <= padded.length; j++)
          feats.push("c:" + padded.slice(j, j + n));
    }
    return feats;
  }

  function decodeTheta(data) {
    var bin = atob(data.theta_b64), bytes = new Uint8Array(bin.length), i;
    for (i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    var theta = new Float32Array(bytes.length), range = data.theta_max - data.theta_min;
    for (i = 0; i < bytes.length; i++) theta[i] = data.theta_min + (bytes[i] / 255) * range;
    return theta;
  }

  function prepare(data) {
    data._theta = decodeTheta(data);
    return data;
  }

  var TEMPERATURE = 1.5, THRESHOLD = 0.25;

  function predict(data, text) {
    var counts = {}, feats = featurize(text), i, idx;
    for (i = 0; i < feats.length; i++) {
      idx = data.vocab[feats[i]];
      if (idx !== undefined) counts[idx] = (counts[idx] || 0) + 1;
    }
    var vec = {}, norm = 0;
    Object.keys(counts).forEach(function (k) {
      vec[k] = (1 + Math.log(counts[k])) * data.idf[k];
      norm += vec[k] * vec[k];
    });
    norm = Math.sqrt(norm);
    var scores = new Array(data.classes).fill(0), c;
    if (norm > 0) {
      Object.keys(vec).forEach(function (k) {
        var v = vec[k] / norm, j = Number(k);
        for (c = 0; c < data.classes; c++)
          scores[c] += v * data._theta[c * data.features + j];
      });
    }
    var scaled = scores.map(function (s) { return s / TEMPERATURE; });
    var max = Math.max.apply(null, scaled), sum = 0, probs = scaled.map(function (s) {
      var e = Math.exp(s - max); sum += e; return e;
    }).map(function (e) { return e / sum; });
    var order = probs.map(function (p, i) { return i; })
      .sort(function (a, b) { return probs[b] - probs[a]; });
    var top = order.slice(0, 3).map(function (i) {
      return {id: data.labels[i].id, title: data.labels[i].title,
              confidence: Math.round(probs[i] * 10000) / 10000};
    });
    var knownWords = tokenize(text).some(function (t) {
      return data.vocab["w:" + t] !== undefined;
    });
    var confidence = probs[order[0]];
    if (confidence < THRESHOLD || !knownWords) {
      return {intent: "unknown", title: "غير متأكد", confidence: confidence, top: top,
        answer: "ما فهمت سؤالك بدقة بعد، أنا نموذج صغير متخصص بالأمن السيبراني وأتعلم. " +
          "جرّب تصيغه بكلمات ثانية، أو اسألني عن: " +
          top.map(function (t) { return t.title; }).join("، ") + "."};
    }
    var best = data.labels[order[0]];
    return {intent: best.id, title: best.title, confidence: confidence,
            top: top, answer: best.answer};
  }

  /* ---- analyzers (port of src/analyzers.py) ---- */
  var BRANDS = ["paypal","apple","google","microsoft","amazon","facebook",
    "instagram","whatsapp","telegram","netflix","binance","roblox","tiktok","snapchat"];
  var BAD_TLDS = ["zip","mov","top","xyz","click","loan","work","support",
    "online","site","live","buzz","gq","tk","ml"];
  var URGENCY = ["عاجل","فورا","فوراً","اليوم","سيغلق","سيُغلق","ايقاف","إيقاف",
    "تحذير اخير","urgent","immediately","suspended","verify now","act now","expire"];
  var CRED_ASK = ["كلمة المرور","كلمة السر","رمز التحقق","الكود","password","otp",
    "verification code","pin","بيانات البطاقة","رقم البطاقة","cvv"];
  var PRIZE = ["فزت","جائزة","هدية مجانية","ربحت","winner","prize","free gift"];

  function level(score) {
    return score >= 60 ? "خطر عالٍ 🔴" : score >= 30 ? "مشبوه 🟠" :
           score >= 10 ? "حذر 🟡" : "يبدو طبيعياً 🟢";
  }
  function anyIn(list, text) {
    return list.some(function (w) { return text.indexOf(w) !== -1; });
  }

  function analyzeUrl(raw) {
    raw = (raw || "").trim();
    var candidate = /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(raw) ? raw : "https://" + raw;
    var parsed;
    try { parsed = new URL(candidate); } catch (e) {
      return {score: 100, level: level(100), host: "",
              flags: ["الرابط غير صالح أو بدون نطاق واضح."]};
    }
    var host = (parsed.hostname || "").toLowerCase(), flags = [], score = 0;
    if (!host || host.indexOf(".") === -1)
      return {score: 100, level: level(100), host: host,
              flags: ["الرابط غير صالح أو بدون نطاق واضح."]};
    if (parsed.protocol !== "https:") { score += 20; flags.push("لا يستخدم HTTPS، فالاتصال غير مشفر."); }
    if (/^\d{1,3}(\.\d{1,3}){3}$/.test(host)) { score += 30; flags.push("النطاق عنوان IP رقمي بدل اسم معروف."); }
    if (parsed.username) { score += 30; flags.push("يحتوي علامة @ التي تخفي الوجهة الحقيقية."); }
    if (host.indexOf("xn--") !== -1) { score += 25; flags.push("نطاق Punycode قد يقلّد حروف مواقع معروفة بصرياً."); }
    var tld = host.split(".").pop();
    if (BAD_TLDS.indexOf(tld) !== -1) { score += 15; flags.push("امتداد النطاق (." + tld + ") شائع بمواقع الاحتيال."); }
    if ((host.match(/-/g) || []).length >= 3) { score += 10; flags.push("شرطات كثيرة بالنطاق، نمط شائع بالمواقع المزيفة."); }
    if (host.length > 30) { score += 10; flags.push("النطاق طويل بشكل غير معتاد."); }
    if ((host.match(/\./g) || []).length >= 4) { score += 10; flags.push("نطاقات فرعية كثيرة قد تخفي النطاق الحقيقي."); }
    for (var i = 0; i < BRANDS.length; i++) {
      var brand = BRANDS[i];
      if (host.indexOf(brand) !== -1 &&
          !new RegExp("(^|\\.)" + brand + "\\.(com|net|org|io|co)(\\.|$)").test(host)) {
        score += 35; flags.push("يذكر اسم «" + brand + "» لكنه ليس نطاقها الرسمي."); break;
      }
    }
    if (/(login|verify|secure|account|update|confirm|signin)/i.test(candidate)) {
      score += 10; flags.push("يحتوي كلمات تسجيل دخول/تحقق شائعة بصفحات التصيّد.");
    }
    score = Math.min(score, 100);
    if (!flags.length)
      flags.push("لا علامات خطر واضحة، لكن هذا لا يضمن الأمان؛ تأكد من النطاق حرفياً.");
    return {score: score, level: level(score), host: host, flags: flags};
  }

  function analyzeMessage(text) {
    text = text || "";
    var lowered = text.toLowerCase(), flags = [], score = 0;
    if (anyIn(URGENCY, lowered)) { score += 25; flags.push("لغة استعجال أو تهديد تدفعك للتصرف دون تفكير."); }
    if (anyIn(CRED_ASK, lowered)) { score += 35; flags.push("يطلب كلمة مرور أو رمز تحقق أو بيانات بطاقة؛ الجهات الحقيقية لا تطلبها."); }
    if (anyIn(PRIZE, lowered)) { score += 20; flags.push("وعد بجائزة أو هدية، طُعم احتيالي كلاسيكي."); }
    var urls = text.match(/https?:\/\/[^\s]+|www\.[^\s]+/g) || [];
    if (urls.length) {
      var worst = Math.max.apply(null, urls.map(function (u) { return analyzeUrl(u).score; }));
      if (worst >= 30) { score += 25; flags.push("يحتوي رابطاً مشبوهاً حسب فحص الروابط."); }
      else { score += 5; flags.push("يحتوي رابطاً؛ تحقق من وجهته قبل الضغط."); }
    }
    score = Math.min(score, 100);
    if (!flags.length)
      flags.push("لا علامات تصيّد واضحة، لكن تحقق دائماً من هوية المرسل بقناة ثانية.");
    return {score: score, level: level(score), flags: flags};
  }

  function passwordStrength(pw) {
    pw = pw || "";
    var pool = 0;
    if (/[a-z]/.test(pw)) pool += 26;
    if (/[A-Z]/.test(pw)) pool += 26;
    if (/[0-9]/.test(pw)) pool += 10;
    if (/[^a-zA-Z0-9]/.test(pw)) pool += 33;
    var bits = pool ? pw.length * Math.log2(pool) : 0, notes = [];
    if (/password|123456|qwerty|admin|letmein|iloveyou|football|monkey|dragon|123123|111111|abc123/i.test(pw)) {
      bits -= 30; notes.push("يحتوي نمطاً شائعاً بقوائم كلمات المرور المسربة.");
    }
    if (/(.)\1{2,}/.test(pw)) { bits -= 10; notes.push("تكرار نفس الحرف يضعفها."); }
    if (/(012|123|234|345|456|567|678|789|abc|bcd|cde)/i.test(pw)) {
      bits -= 10; notes.push("تسلسل متوقع بالأحرف أو الأرقام.");
    }
    if (pw.length < 12) notes.push("أقصر من 12 حرفاً؛ الطول أهم عامل.");
    bits = Math.max(bits, 0);
    var lvl = bits >= 80 ? "قوية جداً 🟢" : bits >= 60 ? "قوية 🟢" :
              bits >= 40 ? "متوسطة 🟡" : bits >= 25 ? "ضعيفة 🟠" : "ضعيفة جداً 🔴";
    return {entropy_bits: Math.round(bits * 10) / 10, level: lvl,
            length: pw.length, notes: notes.length ? notes : ["لا أنماط ضعيفة واضحة."]};
  }

  var api = {prepare: prepare, predict: predict, analyzeUrl: analyzeUrl,
             analyzeMessage: analyzeMessage, passwordStrength: passwordStrength,
             normalizeText: normalizeText, tokenize: tokenize};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.G7Shield = api;
})(typeof window !== "undefined" ? window : globalThis);
