from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict
from datetime import datetime
from enum import Enum


class InputMode(str, Enum):
    TYPED = "typed"
    UPLOAD = "upload"
    RECORD = "record"


class RiskCategory(str, Enum):
    LEGAL = "legal"
    DIPLOMATIC = "diplomatic"
    INTERAGENCY = "interagency"
    COMMS = "comms"
    CLASSIFICATION = "classification"
    PRIVACY = "privacy"


class Finding(BaseModel):
    category: RiskCategory
    severity: int = Field(ge=0, le=4)
    evidence_snippet: str
    rationale: str
    policy_clause_ref: str = Field(default="")
    suggested_edit: Optional[str] = None
    paraphrase_explanation: Optional[str] = None

    @field_validator('severity', mode='before')
    @classmethod
    def coerce_severity(cls, v):
        if isinstance(v, str):
            try:
                return int(v)
            except ValueError:
                return 0
        return v


class TextStats(BaseModel):
    char_count: int = 0
    word_count: int = 0
    paragraph_count: int = 0


class ResultDistribution(BaseModel):
    by_category: Dict[str, int] = Field(default_factory=dict)
    by_severity: Dict[int, int] = Field(default_factory=dict)


class ScanResult(BaseModel):
    model_config = {"protected_namespaces": ()}
    
    run_id: str = ""
    doc_id: str
    input_mode: InputMode
    timestamp_utc: datetime
    policy_version: str
    model_id: str
    overall_risk_level: int = Field(ge=0, le=4)
    findings: List[Finding]
    safe_to_send: bool
    text_stats: Optional[TextStats] = None
    distribution: Optional[ResultDistribution] = None

    def to_jsonl_line(self) -> str:
        import json
        data = self.model_dump(mode='json')
        data['timestamp_utc'] = self.timestamp_utc.isoformat()
        return json.dumps(data)


class ModelResponseSchema(BaseModel):
    """Schema for validating model JSON response."""
    overall_risk_level: int = Field(ge=0, le=4)
    findings: List[Dict] = Field(default_factory=list)

    @field_validator('overall_risk_level', mode='before')
    @classmethod
    def coerce_risk_level(cls, v):
        if isinstance(v, str):
            try:
                return int(v)
            except ValueError:
                return 0
        return v


class TranscriptionResult(BaseModel):
    text: str
    confidence: Optional[float] = None
    duration_seconds: Optional[float] = None
