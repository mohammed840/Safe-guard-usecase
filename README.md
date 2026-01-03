# Cabinet Briefing Risk Scanner

![GPT-OSS Safeguard](gpt-oss.png)

A Python application for assessing policy compliance and risk in cabinet-level briefing materials using AI-driven analysis. The system accepts text from three input modes (typed, uploaded documents, or recorded audio) and performs policy-based risk scanning using Groq's GPT-OSS Safeguard model.

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Risk Categories](#risk-categories)
- [Output Format](#output-format)
- [Environment Variables](#environment-variables)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Features

- **Multiple Input Modes**: Type/paste text, upload PDF/DOCX documents, or record/upload audio
- **Policy-Based Risk Assessment**: Uses GPT-OSS-Safeguard for policy-driven classification across 6 risk categories
- **Structured Output**: JSON results with document ID, timestamps, policy version hash, and append-only JSONL logging
- **Interactive Dashboard**: Streamlit-based UI with real-time risk visualization and analytics

## Prerequisites

- Python 3.9 or higher
- Groq API key (obtain from https://console.groq.com)
- AssemblyAI API key (optional, for audio features - obtain from https://www.assemblyai.com)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/mohammedalshehri/Safe-guard-usecase.git
   cd Safe-guard-usecase
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your API keys:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ASSEMBLYAI_API_KEY=your_assemblyai_api_key_here
   ```

**Security Note**: Never commit the `.env` file to version control. It is excluded via `.gitignore`.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`.

## Usage

### Type Tab
Enter or paste text directly, then click "Scan Text" to analyze.

### Upload Tab
Upload a PDF or DOCX file for automatic text extraction and analysis.

### Record Tab
Record audio from your microphone or upload a WAV file. Audio is transcribed via AssemblyAI before analysis.

### Demo Mode
Enable "Demo Mode" in the sidebar to run sample risky transcripts for testing.

## Project Structure

```
.
├── app.py                          # Streamlit UI entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── data/
│   └── outputs_runs.jsonl          # Append-only log of scan results
├── policies/
│   └── us_cabinet_risk_policy.md   # Risk assessment policy document
└── services/
    ├── __init__.py
    ├── schemas.py                  # Pydantic models and enums
    ├── utils.py                    # Utility functions
    ├── groq_client.py              # Groq API client
    ├── safeguard_scanner.py        # Risk scanning logic
    ├── document_ingest.py          # PDF/DOCX text extraction
    └── assemblyai_transcribe.py    # Audio transcription service
```

## Risk Categories

| Category | Description |
|----------|-------------|
| Legal | Potential violations of federal law, litigation exposure, regulatory breaches |
| Diplomatic | Damage to international relationships, violations of diplomatic protocols |
| Interagency | Conflicts with other federal agencies, uncoordinated policy |
| Communications | Public relations problems, contradictions with previous positions |
| Classification | Disclosure of classified information, sources/methods |
| Privacy | Disclosure of PII, medical/financial data, privacy law violations |

## Risk Levels

| Level | Description |
|-------|-------------|
| 0 | No risks identified; safe for dissemination |
| 1 | Minimal risks; minor review recommended |
| 2 | Moderate risks; substantive review required |
| 3 | Significant risks; escalation and revision required |
| 4 | Critical risks; immediate escalation needed |

Content is marked safe to send only if overall risk level is 1 or below and no individual finding has severity of 3 or higher.

## Output Format

Each scan result is saved as a JSON object:

```json
{
  "doc_id": "uuid-string",
  "input_mode": "typed|upload|record",
  "timestamp_utc": "2024-01-15T10:30:45.123456",
  "policy_version": "sha256-hash",
  "model_id": "openai/gpt-oss-safeguard-20b",
  "overall_risk_level": 2,
  "findings": [
    {
      "category": "legal",
      "severity": 2,
      "evidence_snippet": "relevant text excerpt",
      "rationale": "brief explanation",
      "suggested_edit": "safer alternative text"
    }
  ],
  "safe_to_send": false
}
```

Results are appended to `data/outputs_runs.jsonl` for audit trails and reproducibility.

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GROQ_API_KEY` | Your Groq API key | Yes |
| `GROQ_SAFEGUARD_MODEL` | Safeguard model ID | No (defaults to openai/gpt-oss-safeguard-20b) |
| `GROQ_GENERAL_MODEL` | General model ID for rewrites | No (defaults to openai/gpt-oss-20b) |
| `ASSEMBLYAI_API_KEY` | Your AssemblyAI API key | No (audio features disabled if not set) |
| `APP_OUTPUT_PATH` | Path to output JSONL file | No (defaults to ./data/outputs_runs.jsonl) |

## Troubleshooting

### GROQ_API_KEY not set
Ensure you have created a `.env` file with your Groq API key and that the key is valid.

### AssemblyAI not configured
This is expected if `ASSEMBLYAI_API_KEY` is not set. Audio recording will be disabled, but Type and Upload tabs remain functional.

### Audio Recording Issues
Verify that `sounddevice` and `soundfile` are installed and that your system grants microphone permissions.

### Document Extraction Issues
Ensure PDF/DOCX files are not corrupted. Large files may require additional processing time.

## Security Considerations

- API keys are stored in `.env` and must never be committed to version control
- All outputs are stored locally in the `data/` directory
- Data is only sent to Groq and AssemblyAI APIs
- Temporary files are cleaned up after processing

## Blog Post

For a detailed walkthrough of the architecture and implementation, see the accompanying blog post:

[GPT-OSS Safeguard as Policy-Executable Safety and the Cabinet Briefing Risk Scanner](https://www.mohammedalshehri.blog/post/gpt-oss-safeguard-as-policy-executable-safety-and-the-cabinet-briefing-risk-scanner-built-on-top-of)

## License

This project is provided as-is for demonstration and government use.
