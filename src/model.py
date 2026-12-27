"""G7 Shield AI — a small cybersecurity intent model trained from scratch.

Pipeline: Arabic-aware normalization -> word/char n-gram TF-IDF ->
multinomial Naive Bayes classifier (NumPy only). Naive Bayes beat
softmax regression and centroid baselines in cross-validation on this
small specialized dataset (91% vs 88-89%), so it is the shipped model.
No external ML libraries: training and inference are implemented here.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 42

_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_TOKEN = re.compile(r"[a-z0-9_]+|[؀-ۿ]+")
_CHAR_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
    "ۀ": "ه", "ے": "ي",
})


def normalize_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = _DIACRITICS.sub("", text)
    text = text.translate(_CHAR_MAP)
    return text


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize_text(text))


def featurize(text: str) -> list[str]:
    """Word unigrams+bigrams and character n-grams (helps Arabic variants)."""
    tokens = tokenize(text)
    feats: list[str] = []
    feats.extend(f"w:{t}" for t in tokens)
    feats.extend(f"w:{a} {b}" for a, b in zip(tokens, tokens[1:]))
    for tok in tokens:
        padded = f" {tok} "
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                feats.append(f"c:{padded[i:i + n]}")
    return feats


class TfidfVectorizer:
    def __init__(self, max_features: int = 6000, min_df: int = 1):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float64)

    def _fit_feats(self, feats_list: list[list[str]]) -> None:
        df: Counter[str] = Counter()
        for feats in feats_list:
            df.update(set(feats))
        ranked = sorted((kv for kv in df.items() if kv[1] >= self.min_df),
                        key=lambda kv: (-kv[1], kv[0]))
        kept = sorted(f for f, _ in ranked[: self.max_features])
        self.vocab = {f: i for i, f in enumerate(kept)}
        n_docs = len(feats_list)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df[f])) + 1.0 for f in kept],
            dtype=np.float64,
        )

    def _transform_feats(self, feats_list: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(feats_list), len(self.vocab)), dtype=np.float32)
        for row, feats in enumerate(feats_list):
            counts = Counter(f for f in feats if f in self.vocab)
            for feat, count in counts.items():
                j = self.vocab[feat]
                X[row, j] = (1.0 + math.log(count)) * self.idf[j]
            norm = np.linalg.norm(X[row])
            if norm > 0:
                X[row] /= norm
        return X

    def fit(self, texts: list[str]) -> "TfidfVectorizer":
        self._fit_feats([featurize(t) for t in texts])
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._transform_feats([featurize(t) for t in texts])

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        feats_list = [featurize(t) for t in texts]
        self._fit_feats(feats_list)
        return self._transform_feats(feats_list)


class NaiveBayesClassifier:
    """Multinomial Naive Bayes over TF-IDF features, from scratch.

    A uniform class prior is used so intents with more curated keywords
    do not dominate. Scores are converted to probabilities with a
    temperature so the reported confidence is not overconfident.
    """

    TEMPERATURE = 1.5

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.theta = np.zeros((0, 0), dtype=np.float32)  # log P(feature|class)

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "NaiveBayesClassifier":
        theta = np.full((n_classes, X.shape[1]), self.alpha, dtype=np.float64)
        for cls in range(n_classes):
            theta[cls] += X[y == cls].sum(axis=0)
        theta /= theta.sum(axis=1, keepdims=True)
        self.theta = np.log(theta).astype(np.float32)
        return self

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        return X @ self.theta.T

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_scores(X) / self.TEMPERATURE
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)


def load_entries(data_path: str | Path) -> list[dict]:
    with open(data_path, encoding="utf-8") as fh:
        return json.load(fh)["entries"]


def _dataset(entries: list[dict]) -> tuple[list[str], np.ndarray]:
    texts, labels = [], []
    for idx, entry in enumerate(entries):
        for example in entry["examples"]:
            texts.append(example)
            labels.append(idx)
    return texts, np.array(labels)


_AUGMENT_TEMPLATES = ["{k}", "شنو {k}", "شلون {k}", "احجيلي عن {k}",
                      "عندي مشكلة {k}", "{k} شنو الحل", "شلون احمي نفسي {k}",
                      "سؤال عن {k}", "اريد اعرف {k}", "{k} بالتفصيل"]


def _augmented(entries: list[dict], data_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Generate phrasing variants from curated per-intent keywords."""
    keywords_path = Path(data_path).parent / "keywords.json"
    if not keywords_path.exists():
        return [], np.array([], dtype=int)
    keywords = json.loads(keywords_path.read_text(encoding="utf-8"))
    texts, labels = [], []
    for idx, entry in enumerate(entries):
        for keyword in keywords.get(entry["id"], []):
            for template in _AUGMENT_TEMPLATES:
                texts.append(template.format(k=keyword))
                labels.append(idx)
    return texts, np.array(labels)


def _fit_classifier(texts: list[str], labels: np.ndarray, n_classes: int):
    vectorizer = TfidfVectorizer(min_df=2)
    X = vectorizer.fit_transform(texts)
    classifier = NaiveBayesClassifier(alpha=0.1).fit(X, labels, n_classes)
    return vectorizer, classifier, X


def train_model(data_path: str | Path, out_dir: str | Path) -> dict:
    entries = load_entries(data_path)
    texts, y = _dataset(entries)
    aug_texts, aug_y = _augmented(entries, data_path)

    # 4-fold stratified cross-validation. Validation folds contain only
    # original hand-written phrasings the fold model never trained on;
    # augmented keyword variants are training material in every fold.
    rng = np.random.default_rng(SEED)
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(y):
        by_class[int(label)].append(i)
    folds: list[list[int]] = [[] for _ in range(4)]
    for idxs in by_class.values():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        for j, idx in enumerate(shuffled):
            folds[j % 4].append(idx)
    fold_accuracies = []
    for val_idx in folds:
        val_set = set(val_idx)
        train_idx = [i for i in range(len(y)) if i not in val_set]
        fold_texts = [texts[i] for i in train_idx] + aug_texts
        fold_y = np.concatenate([y[train_idx], aug_y])
        vec, clf, _ = _fit_classifier(fold_texts, fold_y, len(entries))
        pred = clf.predict_proba(
            vec.transform([texts[i] for i in val_idx])).argmax(axis=1)
        fold_accuracies.append(float(np.mean(pred == y[val_idx])))
    cv_accuracy = float(np.mean(fold_accuracies))

    # Final model on all data.
    all_texts = texts + aug_texts
    all_y = np.concatenate([y, aug_y])
    vectorizer, model, X = _fit_classifier(all_texts, all_y, len(entries))
    train_accuracy = float(np.mean(model.predict_proba(X).argmax(axis=1) == all_y))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "model.npz", theta=model.theta, idf=vectorizer.idf)
    (out / "vocab.json").write_text(
        json.dumps(vectorizer.vocab, ensure_ascii=False), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(
        [{"id": e["id"], "title": e["title"], "answer": e["answer"]} for e in entries],
        ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = {
        "model": "G7 Shield AI v0.1.0",
        "architecture": ("Arabic normalization + word/char n-gram TF-IDF + "
                         "multinomial Naive Bayes (alpha=0.1, NumPy, from scratch)"),
        "intents": len(entries),
        "handwritten_examples": len(texts),
        "augmented_examples": len(aug_texts),
        "training_examples": len(all_texts),
        "features": int(X.shape[1]),
        "parameters": int(model.theta.size),
        "cross_validation": {
            "folds": 4,
            "validated_on": "hand-written phrasings held out per fold",
            "fold_accuracies": [round(a, 4) for a in fold_accuracies],
            "mean_accuracy": round(cv_accuracy, 4),
        },
        "train_accuracy": round(train_accuracy, 4),
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    return metrics


class CyberModel:
    """Inference wrapper around the trained artifacts."""

    CONFIDENCE_THRESHOLD = 0.25

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        weights = np.load(model_dir / "model.npz")
        self.vectorizer = TfidfVectorizer()
        self.vectorizer.vocab = json.loads(
            (model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.vectorizer.idf = weights["idf"]
        self.classifier = NaiveBayesClassifier()
        self.classifier.theta = weights["theta"]
        self.labels = json.loads(
            (model_dir / "labels.json").read_text(encoding="utf-8"))

    def predict(self, text: str) -> dict:
        probs = self.classifier.predict_proba(
            self.vectorizer.transform([text]))[0]
        order = np.argsort(probs)[::-1]
        top = [{"id": self.labels[i]["id"], "title": self.labels[i]["title"],
                "confidence": round(float(probs[i]), 4)} for i in order[:3]]
        best = self.labels[int(order[0])]
        confidence = float(probs[order[0]])
        known_words = [t for t in tokenize(text)
                       if f"w:{t}" in self.vectorizer.vocab]
        if confidence < self.CONFIDENCE_THRESHOLD or not known_words:
            suggestions = "، ".join(t["title"] for t in top)
            return {
                "intent": "unknown", "title": "غير متأكد",
                "confidence": round(confidence, 4), "top": top,
                "answer": ("ما فهمت سؤالك بدقة بعد، أنا نموذج صغير متخصص "
                           "بالأمن السيبراني وأتعلم. جرّب تصيغه بكلمات ثانية، "
                           f"أو اسألني عن: {suggestions}."),
            }
        return {"intent": best["id"], "title": best["title"],
                "confidence": round(confidence, 4), "top": top,
                "answer": best["answer"]}
