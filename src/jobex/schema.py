"""Pydantic output schema. Every field is value + confidence + source + evidence spans."""
from __future__ import annotations

from datetime import date
from typing import Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, Field

RoleType = Literal[
    "werkstudent", "praktikum", "abschlussarbeit", "ausbildung", "dual_studium",
    "minijob", "freelance", "trainee", "vollzeit", "teilzeit",
]
RemotePolicy = Literal["remote", "hybrid", "onsite"]
SalaryPeriod = Literal["hour", "day", "month", "year"]
Source = Literal["rule", "ner", "llm"]
CEFR = Literal["A1", "A2", "B1", "B2", "C1", "C2"]

ROLE_TYPES: tuple[str, ...] = RoleType.__args__  # type: ignore[attr-defined]
REMOTE_POLICIES: tuple[str, ...] = RemotePolicy.__args__  # type: ignore[attr-defined]
PERIODS: tuple[str, ...] = SalaryPeriod.__args__  # type: ignore[attr-defined]
CEFR_LEVELS: tuple[str, ...] = CEFR.__args__  # type: ignore[attr-defined]

FIELD_NAMES = (
    "role_type", "hours_per_week", "languages", "salary", "deadline", "location", "remote_policy",
)


class Evidence(BaseModel):
    """Character offsets into the *original* input text (text[start:end] == text)."""
    text: str
    start: int
    end: int


class Hours(BaseModel):
    min: float
    max: float


class Salary(BaseModel):
    min: float
    max: float
    currency: Literal["EUR"] = "EUR"
    period: Optional[SalaryPeriod] = None
    period_inferred: bool = Field(False, description="True if the period was guessed from the amount's magnitude")


class LanguageReq(BaseModel):
    language: str
    cefr: Optional[CEFR] = None
    level_text: Optional[str] = Field(None, description="Non-CEFR level wording, e.g. 'fließend', 'native'")
    requirement: Optional[Literal["required", "preferred"]] = None
    evidence: Optional[Evidence] = None


T = TypeVar("T")


class FieldResult(BaseModel, Generic[T]):
    value: Optional[T] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Heuristic score, not a calibrated probability")
    source: Optional[Source] = None
    evidence: list[Evidence] = Field(default_factory=list)

    @classmethod
    def empty(cls) -> "FieldResult[T]":
        return cls(value=None, confidence=0.0, source=None, evidence=[])


class Meta(BaseModel):
    version: str
    pipeline: str = Field(description="e.g. 'rules', 'rules+ner', 'rules+ner+llm'")
    ner_available: bool
    llm_available: bool
    llm_used: bool = False
    llm_fields_requested: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    role_type: FieldResult[RoleType]
    hours_per_week: FieldResult[Hours]
    languages: FieldResult[list[LanguageReq]]
    salary: FieldResult[Salary]
    deadline: FieldResult[date]
    location: FieldResult[str]
    remote_policy: FieldResult[RemotePolicy]
    meta: Meta


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    use_llm: bool = True
    use_ner: bool = True
    today: Optional[date] = Field(None, description="Reference date for deadlines without a year")
