import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any, Dict, Iterable, List, Sequence, Tuple


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class UserInput:
    input_id: str
    workspace_id: str
    input_type: str
    text: str
    source: str = "manual"
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "UserInput":
        return cls(
            input_id=str(payload["input_id"]),
            workspace_id=str(payload["workspace_id"]),
            input_type=str(payload.get("input_type", "text")),
            text=str(payload["text"]).strip(),
            source=str(payload.get("source", "manual")),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(frozen=True)
class SearchMatch:
    rank: int
    input_id: str
    score: float
    text: str
    input_type: str
    source: str
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class SearchResponse:
    trace_id: str
    query: str
    model_name: str
    model_version: str
    latency_ms: int
    top_match: SearchMatch | None
    matches: List[SearchMatch]


class TextPreprocessor:
    STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "for",
        "i",
        "in",
        "is",
        "me",
        "my",
        "need",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }

    def tokenize(self, text: str) -> List[str]:
        tokens = TOKEN_PATTERN.findall(text.lower())
        return [token for token in tokens if token not in self.STOPWORDS and len(token) > 1]


class TfidfVectorizer:
    def __init__(self, preprocessor: TextPreprocessor | None = None) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        self.document_frequency: Dict[str, int] = {}
        self.document_count = 0

    def fit(self, documents: Sequence[str]) -> None:
        self.document_count = len(documents)
        df: Dict[str, int] = defaultdict(int)
        for document in documents:
            unique_tokens = set(self.preprocessor.tokenize(document))
            for token in unique_tokens:
                df[token] += 1
        self.document_frequency = dict(df)

    def transform(self, text: str) -> Dict[str, float]:
        tokens = self.preprocessor.tokenize(text)
        if not tokens:
            return {}

        term_counts = Counter(tokens)
        total_terms = sum(term_counts.values())
        vector: Dict[str, float] = {}

        for token, count in term_counts.items():
            tf = count / total_terms
            df = self.document_frequency.get(token, 0)
            idf = math.log((1 + self.document_count) / (1 + df)) + 1
            vector[token] = tf * idf

        return self._l2_normalize(vector)

    @staticmethod
    def _l2_normalize(vector: Dict[str, float]) -> Dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return vector
        return {key: value / norm for key, value in vector.items()}


class CosineSimilarity:
    @staticmethod
    def score(left: Dict[str, float], right: Dict[str, float]) -> float:
        if not left or not right:
            return 0.0

        if len(left) > len(right):
            left, right = right, left

        return sum(value * right.get(key, 0.0) for key, value in left.items())


class SimilarityIndex:
    def __init__(self, vectorizer: TfidfVectorizer | None = None) -> None:
        self.vectorizer = vectorizer or TfidfVectorizer()
        self.records: List[UserInput] = []
        self.vectors: Dict[str, Dict[str, float]] = {}

    def build(self, records: Sequence[UserInput]) -> None:
        self.records = list(records)
        self.vectorizer.fit([record.text for record in self.records])
        self.vectors = {
            record.input_id: self.vectorizer.transform(record.text)
            for record in self.records
        }

    def search(
        self,
        query: str,
        workspace_id: str,
        top_k: int = 1,
        min_score: float = 0.0,
    ) -> List[SearchMatch]:
        query_vector = self.vectorizer.transform(query)
        scored: List[Tuple[UserInput, float]] = []

        for record in self.records:
            if record.workspace_id != workspace_id:
                continue
            score = CosineSimilarity.score(query_vector, self.vectors[record.input_id])
            if score >= min_score:
                scored.append((record, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            SearchMatch(
                rank=index + 1,
                input_id=record.input_id,
                score=round(score, 4),
                text=record.text,
                input_type=record.input_type,
                source=record.source,
                metadata=record.metadata,
            )
            for index, (record, score) in enumerate(scored[:top_k])
        ]


class SimilaritySearchService:
    model_name = "local_tfidf_cosine_similarity"
    model_version = "1.0.0"

    def __init__(self, index: SimilarityIndex) -> None:
        self.index = index

    def find_similar(
        self,
        query: str,
        workspace_id: str,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> SearchResponse:
        started = time.perf_counter()
        matches = self.index.search(
            query=query,
            workspace_id=workspace_id,
            top_k=top_k,
            min_score=min_score,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        return SearchResponse(
            trace_id=self._trace_id(query, workspace_id),
            query=query,
            model_name=self.model_name,
            model_version=self.model_version,
            latency_ms=latency_ms,
            top_match=matches[0] if matches else None,
            matches=matches,
        )

    @staticmethod
    def _trace_id(query: str, workspace_id: str) -> str:
        raw = f"{workspace_id}:{query}"
        return "trace_" + sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_sample_records() -> List[UserInput]:
    payloads = [
        {
            "input_id": "lead_001",
            "workspace_id": "ws_demo_001",
            "input_type": "lead_message",
            "text": "I need a webinar funnel to collect registrations and send follow-up emails",
            "source": "webinar_landing_page",
            "metadata": {"intent": "webinar_funnel"},
        },
        {
            "input_id": "lead_002",
            "workspace_id": "ws_demo_001",
            "input_type": "lead_message",
            "text": "Looking for a real estate landing page to capture property buyer enquiries",
            "source": "real_estate_template",
            "metadata": {"intent": "real_estate_leads"},
        },
        {
            "input_id": "prompt_003",
            "workspace_id": "ws_demo_001",
            "input_type": "image_prompt",
            "text": "Create a premium coaching hero image for a sales funnel",
            "source": "ai_image_builder",
            "metadata": {"intent": "image_generation"},
        },
        {
            "input_id": "lead_004",
            "workspace_id": "ws_demo_001",
            "input_type": "lead_message",
            "text": "Need automation that sends SMS reminders after someone fills a form",
            "source": "automation_page",
            "metadata": {"intent": "follow_up_automation"},
        },
        {
            "input_id": "lead_005",
            "workspace_id": "ws_other_workspace",
            "input_type": "lead_message",
            "text": "Need a restaurant website with online table booking",
            "source": "website_builder",
            "metadata": {"intent": "restaurant_site"},
        },
    ]
    return [UserInput.from_dict(payload) for payload in payloads]


def run_demo() -> None:
    records = build_sample_records()
    index = SimilarityIndex()
    index.build(records)

    service = SimilaritySearchService(index)
    response = service.find_similar(
        query="Need a landing page for webinar registrations next week",
        workspace_id="ws_demo_001",
        top_k=3,
    )

    print(json.dumps(asdict(response), indent=2))


if __name__ == "__main__":
    run_demo()

