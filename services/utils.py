import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List
from datetime import datetime
import uuid


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def compute_text_hash(text: str) -> str:
    """Compute SHA256 hash of text."""
    return hashlib.sha256(text.encode()).hexdigest()


def generate_doc_id() -> str:
    """Generate a unique document ID."""
    return str(uuid.uuid4())


def generate_run_id() -> str:
    """Generate a unique run ID."""
    return str(uuid.uuid4())


def get_utc_timestamp() -> datetime:
    """Get current UTC timestamp."""
    return datetime.utcnow()


def append_jsonl(file_path: str, data: dict) -> None:
    """Append a JSON object as a line to a JSONL file."""
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a") as f:
        f.write(json.dumps(data) + "\n")


def read_jsonl(file_path: str) -> list:
    """Read all lines from a JSONL file."""
    if not Path(file_path).exists():
        return []
    lines = []
    with open(file_path, "r") as f:
        for line in f:
            if line.strip():
                try:
                    lines.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return lines


def ensure_directory(dir_path: str) -> None:
    """Ensure a directory exists."""
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def compute_text_stats(text: str) -> Dict[str, int]:
    """Compute statistics for a text string."""
    if not text:
        return {"char_count": 0, "word_count": 0, "paragraph_count": 0}
    
    char_count = len(text)
    word_count = len(text.split())
    paragraphs = [p for p in text.split('\n\n') if p.strip()]
    paragraph_count = max(1, len(paragraphs))
    
    return {
        "char_count": char_count,
        "word_count": word_count,
        "paragraph_count": paragraph_count
    }


def compute_distribution(findings: List[Dict]) -> Dict[str, Dict]:
    """Compute distribution of findings by category and severity."""
    by_category: Dict[str, int] = {}
    by_severity: Dict[int, int] = {}
    
    for finding in findings:
        cat = finding.get("category", "comms")
        if hasattr(cat, "value"):
            cat = cat.value
        by_category[cat] = by_category.get(cat, 0) + 1
        
        sev = finding.get("severity", 0)
        if isinstance(sev, str):
            try:
                sev = int(sev)
            except ValueError:
                sev = 0
        by_severity[sev] = by_severity.get(sev, 0) + 1
    
    return {
        "by_category": by_category,
        "by_severity": by_severity
    }


def get_severity_color(severity: int) -> str:
    """Get color for severity level."""
    colors = {
        0: "#22c55e",  # green
        1: "#84cc16",  # light green
        2: "#f59e0b",  # amber
        3: "#f97316",  # orange
        4: "#ef4444",  # red
    }
    return colors.get(severity, "#6b7280")


def get_severity_label(severity: int) -> str:
    """Get label for severity level."""
    labels = {
        0: "None",
        1: "Low",
        2: "Moderate",
        3: "High",
        4: "Critical"
    }
    return labels.get(severity, "Unknown")


def highlight_text_with_findings(text: str, findings: List[Dict]) -> str:
    """Generate HTML with highlighted findings in text."""
    if not findings or not text:
        return text
    
    highlighted = text
    replacements = []
    
    for finding in findings:
        snippet = finding.get("evidence_snippet", "")
        if not snippet or len(snippet) < 3:
            continue
        
        severity = finding.get("severity", 0)
        if isinstance(severity, str):
            try:
                severity = int(severity)
            except ValueError:
                severity = 0
        
        color = get_severity_color(severity)
        category = finding.get("category", "")
        if hasattr(category, "value"):
            category = category.value
        
        escaped_snippet = re.escape(snippet)
        pattern = re.compile(escaped_snippet, re.IGNORECASE)
        
        match = pattern.search(highlighted)
        if match:
            original = match.group(0)
            replacement = f'<mark style="background-color: {color}40; border-left: 3px solid {color}; padding: 2px 4px;" title="{category.upper()}: Severity {severity}">{original}</mark>'
            replacements.append((match.start(), match.end(), replacement, original))
    
    replacements.sort(key=lambda x: x[0], reverse=True)
    
    for start, end, replacement, original in replacements:
        highlighted = highlighted[:start] + replacement + highlighted[end:]
    
    return highlighted


def format_short_hash(hash_str: str, length: int = 8) -> str:
    """Format a hash string to a shorter display version."""
    if not hash_str:
        return ""
    return hash_str[:length]
