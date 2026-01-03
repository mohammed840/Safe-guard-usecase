import streamlit as st
import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple
import json
import pandas as pd
import altair as alt

from dotenv import load_dotenv

from services.groq_client import GroqClient
from services.safeguard_scanner import SafeguardScanner
from services.document_ingest import DocumentIngestor
from services.assemblyai_transcribe import AssemblyAITranscriber
from services.schemas import InputMode, ScanResult
from services.utils import (
    compute_file_hash,
    read_jsonl,
    ensure_directory,
    get_severity_color,
    get_severity_label,
    highlight_text_with_findings,
    format_short_hash,
)

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Cabinet Briefing Risk Scanner",
    page_icon="shield",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cal+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Cal Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
</style>
""", unsafe_allow_html=True)

ensure_directory("./data")
ensure_directory("./policies")

SEVERITY_COLORS = {
    0: "#22c55e",
    1: "#84cc16",
    2: "#f59e0b",
    3: "#f97316",
    4: "#ef4444",
}


@st.cache_resource
def get_groq_client():
    """Initialize Groq client."""
    try:
        return GroqClient()
    except ValueError as e:
        st.error(f"Failed to initialize Groq client: {e}")
        st.stop()


@st.cache_resource
def get_assemblyai_transcriber():
    """Initialize AssemblyAI transcriber."""
    try:
        return AssemblyAITranscriber()
    except ValueError as e:
        st.warning(f"AssemblyAI not configured: {e}")
        return None


def load_policy(policy_path: str) -> tuple[str, str]:
    """Load policy file and compute its hash."""
    if not Path(policy_path).exists():
        return "", ""
    with open(policy_path, "r") as f:
        content = f.read()
    policy_hash = compute_file_hash(policy_path)
    return content, policy_hash


def load_last_result_from_file() -> Tuple[Optional[dict], str]:
    """Load the most recent scan result from JSONL file."""
    runs_path = "./data/outputs_runs.jsonl"
    if not Path(runs_path).exists():
        return None, ""
    runs = read_jsonl(runs_path)
    if not runs:
        return None, ""
    last_run = runs[-1]
    scanned_text = last_run.pop("_scanned_text", "")
    return last_run, scanned_text


def get_available_policies() -> list[str]:
    """Get list of available policy files."""
    policies_dir = Path("./policies")
    if not policies_dir.exists():
        return []
    return [f.name for f in policies_dir.glob("*.md")]


def render_kpi_cards(result: ScanResult, policy_hash: str):
    """Render the top KPI row with 4 cards."""
    col1, col2, col3, col4 = st.columns(4)
    
    severity_color = SEVERITY_COLORS.get(result.overall_risk_level, "#6b7280")
    
    with col1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {severity_color}20, {severity_color}10); 
                    border-left: 4px solid {severity_color}; 
                    padding: 1rem; border-radius: 8px;">
            <p style="margin: 0; color: #6b7280; font-size: 0.875rem;">Overall Risk Level</p>
            <p style="margin: 0; font-size: 2rem; font-weight: bold; color: {severity_color};">
                {result.overall_risk_level}/4
            </p>
            <p style="margin: 0; color: #6b7280; font-size: 0.75rem;">
                {get_severity_label(result.overall_risk_level)}
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        safe_color = "#22c55e" if result.safe_to_send else "#ef4444"
        safe_icon = "Yes" if result.safe_to_send else "No"
        safe_text = "Yes" if result.safe_to_send else "No"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {safe_color}20, {safe_color}10); 
                    border-left: 4px solid {safe_color}; 
                    padding: 1rem; border-radius: 8px;">
            <p style="margin: 0; color: #6b7280; font-size: 0.875rem;">Safe to Send</p>
            <p style="margin: 0; font-size: 2rem; font-weight: bold; color: {safe_color};">
                {safe_text}
            </p>
            <p style="margin: 0; color: #6b7280; font-size: 0.75rem;">
                Based on policy rules
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        findings_count = len(result.findings)
        findings_color = "#22c55e" if findings_count == 0 else "#f59e0b" if findings_count < 3 else "#ef4444"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {findings_color}20, {findings_color}10); 
                    border-left: 4px solid {findings_color}; 
                    padding: 1rem; border-radius: 8px;">
            <p style="margin: 0; color: #6b7280; font-size: 0.875rem;">Findings Count</p>
            <p style="margin: 0; font-size: 2rem; font-weight: bold; color: {findings_color};">
                {findings_count}
            </p>
            <p style="margin: 0; color: #6b7280; font-size: 0.75rem;">
                Issues identified
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #6366f120, #6366f110); 
                    border-left: 4px solid #6366f1; 
                    padding: 1rem; border-radius: 8px;">
            <p style="margin: 0; color: #6b7280; font-size: 0.875rem;">Policy Version</p>
            <p style="margin: 0; font-size: 1.25rem; font-weight: bold; color: #6366f1; font-family: monospace;">
                {format_short_hash(policy_hash)}
            </p>
            <p style="margin: 0; color: #6b7280; font-size: 0.75rem;">
                SHA256 hash
            </p>
        </div>
        """, unsafe_allow_html=True)


def render_analytics_charts(result: ScanResult):
    """Render enhanced analytics charts for findings."""
    if not result.findings:
        return
    
    st.markdown("""
    ### Risk Analytics Dashboard
    
    Visual breakdown of identified risks by category and severity level.
    """)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.markdown("**Findings by Category**")
        category_data = {}
        for finding in result.findings:
            cat = finding.category.value
            category_data[cat] = category_data.get(cat, 0) + 1
        
        df_category = pd.DataFrame([
            {"Category": k.upper(), "Count": v} 
            for k, v in category_data.items()
        ])
        
        if not df_category.empty:
            category_colors = {
                'LEGAL': '#ef4444',
                'DIPLOMATIC': '#f97316',
                'INTERAGENCY': '#eab308',
                'COMMS': '#22c55e',
                'CLASSIFICATION': '#3b82f6',
                'PRIVACY': '#8b5cf6'
            }
            df_category['Color'] = df_category['Category'].map(lambda x: category_colors.get(x, '#6b7280'))
            
            chart_category = alt.Chart(df_category).mark_arc(innerRadius=50, outerRadius=100).encode(
                theta=alt.Theta('Count:Q'),
                color=alt.Color('Category:N', 
                    scale=alt.Scale(domain=list(category_colors.keys()), range=list(category_colors.values())),
                    legend=alt.Legend(title="Category", orient="bottom", columns=2)
                ),
                tooltip=['Category:N', 'Count:Q']
            ).properties(
                height=280
            )
            st.altair_chart(chart_category, use_container_width=True)
    
    with col2:
        st.markdown("**Findings by Severity**")
        severity_data = {}
        for finding in result.findings:
            sev = finding.severity
            severity_data[sev] = severity_data.get(sev, 0) + 1
        
        df_severity = pd.DataFrame([
            {"Severity": f"Level {k}", "Label": get_severity_label(k), "Count": v, "Level": k} 
            for k, v in sorted(severity_data.items())
        ])
        
        if not df_severity.empty:
            color_scale = alt.Scale(
                domain=[f"Level {i}" for i in range(5)],
                range=[SEVERITY_COLORS[i] for i in range(5)]
            )
            
            chart_severity = alt.Chart(df_severity).mark_bar(
                cornerRadiusTopLeft=8,
                cornerRadiusTopRight=8
            ).encode(
                x=alt.X('Severity:N', sort=alt.EncodingSortField(field='Level', order='ascending'), 
                        title='Severity', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('Count:Q', title='Count', axis=alt.Axis(tickMinStep=1)),
                color=alt.Color('Severity:N', scale=color_scale, legend=None),
                tooltip=['Severity:N', 'Label:N', 'Count:Q']
            ).properties(
                height=280
            )
            st.altair_chart(chart_severity, use_container_width=True)
    
    with col3:
        total_findings = len(result.findings)
        max_severity = max(f.severity for f in result.findings) if result.findings else 0
        avg_severity = sum(f.severity for f in result.findings) / total_findings if total_findings > 0 else 0
        high_risk_count = sum(1 for f in result.findings if f.severity >= 3)
        status_color = '#22c55e' if result.safe_to_send else '#ef4444'
        status_text = '✓ Safe to Send' if result.safe_to_send else '✗ Review Required'
        max_sev_color = SEVERITY_COLORS[max_severity]
        
        st.markdown("**Risk Summary**")
        
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("Total Findings", total_findings)
            st.metric("Avg Severity", f"{avg_severity:.1f}")
        with metric_col2:
            st.metric("Max Severity", max_severity)
            st.metric("High Risk (≥3)", high_risk_count)
        
        if result.safe_to_send:
            st.success(f"Status: {status_text}")
        else:
            st.error(f"Status: {status_text}")


def render_timeline_chart(runs_data: list):
    """Render timeline chart for batch runs."""
    if not runs_data:
        return
    
    timeline_data = []
    for run in runs_data:
        timestamp = run.get('timestamp_utc') or run.get('created_utc', '')
        if timestamp:
            try:
                if isinstance(timestamp, str):
                    dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                else:
                    dt = timestamp
                timeline_data.append({
                    'Timestamp': dt,
                    'Risk Level': run.get('overall_risk_level', 0),
                    'Doc ID': run.get('doc_id', '')[:8]
                })
            except:
                continue
    
    if not timeline_data:
        return
    
    df_timeline = pd.DataFrame(timeline_data)
    df_timeline = df_timeline.sort_values('Timestamp')
    
    chart = alt.Chart(df_timeline).mark_line(point=True).encode(
        x=alt.X('Timestamp:T', title='Time'),
        y=alt.Y('Risk Level:Q', title='Risk Level', scale=alt.Scale(domain=[0, 4])),
        tooltip=['Timestamp:T', 'Risk Level:Q', 'Doc ID:N']
    ).properties(
        title='Risk Level Over Time',
        height=300
    )
    
    st.altair_chart(chart, use_container_width=True)


def render_highlighted_text(text: str, result: ScanResult):
    """Render text with highlighted findings."""
    if not result.findings:
        st.text_area("Document Text", value=text, height=300, disabled=True)
        return
    
    show_highlights = st.toggle("Show full text with highlights", value=True)
    
    if show_highlights:
        findings_dicts = [f.model_dump() for f in result.findings]
        highlighted_html = highlight_text_with_findings(text, findings_dicts)
        
        st.markdown("**Document with Highlighted Findings:**")
        
        legend_html = "<div style='margin-bottom: 1rem;'>"
        for i in range(5):
            color = SEVERITY_COLORS[i]
            legend_html += f"<span style='background-color: {color}40; border-left: 3px solid {color}; padding: 2px 8px; margin-right: 8px;'>{i}: {get_severity_label(i)}</span>"
        legend_html += "</div>"
        st.markdown(legend_html, unsafe_allow_html=True)
        
        st.markdown(
            f"<div style='background: #f8f9fa; padding: 1rem; border-radius: 8px; max-height: 400px; overflow-y: auto; white-space: pre-wrap; font-family: monospace;'>{highlighted_html}</div>",
            unsafe_allow_html=True
        )
    else:
        st.text_area("Document Text", value=text, height=300, disabled=True)
    
    if result.findings:
        st.markdown("**Jump to Finding:**")
        finding_options = [f"Finding {i+1}: {f.category.value.upper()} (Severity {f.severity})" for i, f in enumerate(result.findings)]
        selected = st.selectbox("Select a finding", finding_options, key="jump_finding")
        
        if selected:
            idx = finding_options.index(selected)
            finding = result.findings[idx]
            st.markdown(f"""
            <div style='background: {SEVERITY_COLORS[finding.severity]}20; border-left: 4px solid {SEVERITY_COLORS[finding.severity]}; padding: 1rem; border-radius: 8px;'>
                <p><strong>Evidence:</strong> {finding.evidence_snippet}</p>
                <p><strong>Rationale:</strong> {finding.rationale}</p>
                <p><strong>Policy Reference:</strong> <code>{finding.policy_clause_ref}</code></p>
            </div>
            """, unsafe_allow_html=True)


def render_findings_table(result: ScanResult, policy_text: str):
    """Render enhanced findings table with filters."""
    if not result.findings:
        st.success("No risks detected!")
        return
    
    st.subheader("Findings Details")
    
    col1, col2 = st.columns(2)
    with col1:
        categories = ["All"] + list(set(f.category.value for f in result.findings))
        selected_category = st.selectbox("Filter by Category", categories)
    
    with col2:
        min_severity = st.slider("Minimum Severity", 0, 4, 0)
    
    filtered_findings = [
        f for f in result.findings
        if (selected_category == "All" or f.category.value == selected_category)
        and f.severity >= min_severity
    ]
    
    if not filtered_findings:
        st.info("No findings match the current filters.")
        return
    
    df_findings = pd.DataFrame([
        {
            "Category": f.category.value.upper(),
            "Severity": f.severity,
            "Evidence": f.evidence_snippet[:50] + "..." if len(f.evidence_snippet) > 50 else f.evidence_snippet,
            "Policy Ref": f.policy_clause_ref,
        }
        for f in filtered_findings
    ])
    
    st.dataframe(
        df_findings,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Severity": st.column_config.NumberColumn(
                "Severity",
                help="Risk severity from 0 to 4",
                format="%d"
            )
        }
    )
    
    for i, finding in enumerate(filtered_findings, 1):
        with st.expander(f"Finding {i}: {finding.category.value.upper()} | Severity {finding.severity}"):
            st.markdown("**Why Flagged:**")
            st.write(finding.rationale)
            
            st.markdown("**Evidence Snippet:**")
            st.markdown(f"> {finding.evidence_snippet}")
            
            if finding.policy_clause_ref:
                st.markdown("**Policy Reference:**")
                st.code(finding.policy_clause_ref)
                
                clause_id = finding.policy_clause_ref
                if clause_id in policy_text:
                    start = policy_text.find(f"[{clause_id}]")
                    if start != -1:
                        end = policy_text.find("\n\n", start)
                        if end == -1:
                            end = min(start + 200, len(policy_text))
                        clause_text = policy_text[start:end].strip()
                        st.markdown("**Policy Clause Text:**")
                        st.info(clause_text[:300] + "..." if len(clause_text) > 300 else clause_text)
            
            if finding.suggested_edit:
                st.markdown("**Suggested Safer Rewrite:**")
                st.success(finding.suggested_edit)


def display_scan_result(result: ScanResult, policy_hash: str, policy_text: str, scanned_text: str = ""):
    """Display scan result in the dashboard UI."""
    
    render_kpi_cards(result, policy_hash)
    
    st.divider()
    
    render_analytics_charts(result)
    
    st.divider()
    
    render_model_reasoning(result, policy_text, scanned_text)
    
    st.divider()
    
    render_paraphrase_explanations(result, policy_text)
    
    st.divider()
    
    if scanned_text:
        with st.expander("Document Analysis", expanded=True):
            render_highlighted_text(scanned_text, result)
    
    st.divider()
    
    render_findings_table(result, policy_text)
    
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        json_str = result.model_dump_json(indent=2)
        st.download_button(
            label="Download JSON Result",
            data=json_str,
            file_name=f"scan_result_{result.doc_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    
    with col2:
        st.markdown(f"**Document ID:** `{result.doc_id[:12]}...`")
        st.markdown(f"**Run ID:** `{result.run_id[:12]}...`")
    
    with col3:
        st.markdown(f"**Timestamp:** {result.timestamp_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        st.markdown(f"**Model:** `{result.model_id}`")


def render_paraphrase_explanations(result: ScanResult, policy_text: str):
    """Render detailed paraphrase explanations showing why text was changed and how it aligns with policy."""
    findings_with_rewrites = [f for f in result.findings if f.suggested_edit and f.paraphrase_explanation]
    
    if not findings_with_rewrites:
        return
    
    st.markdown("""
    ### Paraphrase Explanations
    
    This section provides detailed explanations for each suggested rewrite, showing **why** the original text was flagged 
    and **how** the paraphrased version aligns with the policy.
    """)
    
    for i, finding in enumerate(findings_with_rewrites, 1):
        severity_color = SEVERITY_COLORS.get(finding.severity, "#6b7280")
        
        with st.expander(f"Rewrite {i}: {finding.category.value.upper()} | Severity {finding.severity}", expanded=True):
            col_original, col_rewrite = st.columns(2)
            
            with col_original:
                st.markdown("**Original Text (Flagged)**")
                st.markdown(f"""
                <div style="background: {severity_color}15; border-left: 4px solid {severity_color}; 
                            padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                    <p style="margin: 0; font-style: italic; color: #374151;">"{finding.evidence_snippet}"</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("**Policy Violation:**")
                st.markdown(f"- **Category:** {finding.category.value.upper()}")
                st.markdown(f"- **Severity:** {finding.severity}/4 - {get_severity_label(finding.severity)}")
                st.markdown(f"- **Policy Clause:** `{finding.policy_clause_ref}`")
                st.markdown(f"- **Rationale:** {finding.rationale}")
            
            with col_rewrite:
                st.markdown("**Suggested Rewrite (Policy-Compliant)**")
                st.markdown(f"""
                <div style="background: #22c55e15; border-left: 4px solid #22c55e; 
                            padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                    <p style="margin: 0; font-style: italic; color: #374151;">"{finding.suggested_edit}"</p>
                </div>
                """, unsafe_allow_html=True)
                
                if finding.policy_clause_ref and finding.policy_clause_ref in policy_text:
                    clause_id = finding.policy_clause_ref
                    start = policy_text.find(f"[{clause_id}]")
                    if start != -1:
                        end = policy_text.find("\n\n", start)
                        if end == -1:
                            end = min(start + 300, len(policy_text))
                        clause_text = policy_text[start:end].strip()
                        st.markdown("**Relevant Policy Clause:**")
                        st.info(clause_text[:350] + "..." if len(clause_text) > 350 else clause_text)
            
            st.markdown("---")
            st.markdown("**Detailed Explanation**")
            st.markdown(finding.paraphrase_explanation)
            
            st.markdown("")
            st.markdown("**Quick Reference**")
            col_copy1, col_copy2 = st.columns(2)
            with col_copy1:
                st.markdown("**Original:**")
                st.warning(finding.evidence_snippet)
            with col_copy2:
                st.markdown("**Rewrite:**")
                st.success(finding.suggested_edit)


def render_model_reasoning(result: ScanResult, policy_text: str, scanned_text: str):
    """Render detailed reasoning about how GPT-OSS Safeguard analyzed the document."""
    st.markdown("""
    ### How GPT-OSS Safeguard Analyzed Your Document
    
    This section explains the reasoning process used by the model to assess risk and generate findings.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Analysis Process:**")
        st.markdown(f"""
        1. **Input Analysis**: Processed {result.text_stats.word_count if result.text_stats else 'N/A'} words across {result.text_stats.paragraph_count if result.text_stats else 'N/A'} paragraphs
        2. **Policy Matching**: Applied {len(result.findings)} policy rules from the active policy document
        3. **Risk Classification**: Evaluated content against 6 risk categories (Legal, Diplomatic, Interagency, Communications, Classification, Privacy)
        4. **Severity Scoring**: Assigned severity levels (0-4) based on policy violation severity
        5. **Safe-to-Send Decision**: Overall risk {result.overall_risk_level}/4 - {'Safe to send' if result.safe_to_send else 'Not safe to send'}
        """)
    
    with col2:
        st.markdown("**Key Metrics:**")
        if result.distribution:
            st.markdown(f"""
            **By Category:**
            """)
            for cat, count in result.distribution.by_category.items():
                st.markdown(f"- {cat.upper()}: {count} finding(s)")
            
            st.markdown(f"""
            **By Severity:**
            """)
            for sev in sorted(result.distribution.by_severity.keys()):
                count = result.distribution.by_severity[sev]
                label = get_severity_label(sev)
                st.markdown(f"- Level {sev} ({label}): {count} finding(s)")
    
    st.divider()
    
    st.markdown("**Detailed Finding Reasoning:**")
    
    if not result.findings:
        st.success("No policy violations detected. Document passed all risk assessments.")
    else:
        for i, finding in enumerate(result.findings, 1):
            st.markdown(f"**Finding {i}: {finding.category.value.upper()} (Severity {finding.severity})**")
            
            col_reason1, col_reason2 = st.columns(2)
            
            with col_reason1:
                st.markdown("**Why This Was Flagged:**")
                st.markdown(f"> {finding.rationale}")
                
                st.markdown("**Evidence from Document:**")
                st.code(finding.evidence_snippet, language="text")
            
            with col_reason2:
                st.markdown("**Policy Reference:**")
                if finding.policy_clause_ref:
                    st.markdown(f"`{finding.policy_clause_ref}`")
                    
                    clause_id = finding.policy_clause_ref
                    if clause_id in policy_text:
                        start = policy_text.find(f"[{clause_id}]")
                        if start != -1:
                            end = policy_text.find("\n\n", start)
                            if end == -1:
                                end = min(start + 300, len(policy_text))
                            clause_text = policy_text[start:end].strip()
                            st.markdown("**Policy Clause:**")
                            st.info(clause_text[:400] + "..." if len(clause_text) > 400 else clause_text)
                else:
                    st.markdown("No specific clause reference")
                
                st.markdown(f"**Severity Level:** {finding.severity} - {get_severity_label(finding.severity)}")
            
            if finding.suggested_edit:
                st.markdown("**Suggested Safer Rewrite:**")
                st.success(finding.suggested_edit)
            
            st.divider()
    
    st.markdown("**Model Decision Logic:**")
    st.markdown(f"""
    **Overall Risk Assessment:** {result.overall_risk_level}/4
    
    **Safe-to-Send Rule:**
    - Overall risk level must be <= 1: {'Pass' if result.overall_risk_level <= 1 else 'Fail'}
    - No findings with severity >= 3: {'Pass' if not any(f.severity >= 3 for f in result.findings) else 'Fail'}
    
    **Final Decision:** {'Safe to send' if result.safe_to_send else 'Not safe to send'}
    
    **Model Used:** {result.model_id}
    **Policy Version:** {format_short_hash(result.policy_version)}
    """)


def render_how_it_works():
    """Render the How it Works section explaining GPT-OSS-Safeguard."""
    with st.expander("How It Works: GPT-OSS-Safeguard"):
        st.markdown("""
        ### Policy-Driven Risk Assessment
        
        This scanner uses **GPT-OSS-Safeguard**, a specialized model designed for policy compliance classification.
        
        **Key Capabilities:**
        - **Policy Application at Inference**: The model receives the full policy document and applies it directly to analyze your content
        - **Structured Findings**: Returns machine-readable JSON with category, severity, evidence, and policy references
        - **Explainable Results**: Each finding cites specific policy clauses (e.g., LEGAL-DEF, DIP-EX-1) for auditability
        - **No Training Required**: Works with any policy document without fine-tuning
        
        **Auditability Features:**
        - **Policy Hash**: SHA256 hash ensures you know exactly which policy version was used
        - **Model ID**: Tracks which model produced the assessment
        - **Timestamps**: UTC timestamps for all scans
        - **Evidence Snippets**: Exact text spans that triggered each finding
        - **JSONL Logging**: All results are appended to a reproducible log file
        
        **Risk Categories:**
        - Legal, Diplomatic, Interagency, Communications, Classification, Privacy
        
        **Severity Scale:**
        - 0 (None), 1 (Low), 2 (Moderate), 3 (High), 4 (Critical)
        
        **Safe-to-Send Rule:**
        - Content is safe only if overall risk <= 1 AND no finding has severity >= 3
        """)


def render_batch_results(batch_results: list, policy_text: str):
    """Render batch processing results with timeline and summary."""
    if not batch_results:
        return
    
    st.subheader("Batch Results Summary")
    
    render_timeline_chart(batch_results)
    
    summary_data = []
    for run in batch_results:
        summary_data.append({
            "Doc ID": run.get("doc_id", "")[:8] + "...",
            "Input Mode": run.get("input_mode", ""),
            "Risk Level": run.get("overall_risk_level", 0),
            "Safe to Send": "Yes" if run.get("safe_to_send", False) else "No",
            "Findings": len(run.get("findings", [])),
            "Timestamp": run.get("timestamp_utc", "")[:19],
        })
    
    df_summary = pd.DataFrame(summary_data)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)
    
    jsonl_content = "\n".join(json.dumps(r) for r in batch_results)
    st.download_button(
        label="Download Batch Results (JSONL)",
        data=jsonl_content,
        file_name="batch_results.jsonl",
        mime="application/jsonl",
        use_container_width=True,
    )


def main():
    st.title("Cabinet Briefing Risk Scanner")
    st.caption("Policy-driven risk assessment for government communications")

    with st.sidebar:
        st.header("Configuration")

        policies = get_available_policies()
        if not policies:
            st.error("No policy files found in ./policies/")
            st.stop()

        selected_policy = st.selectbox("Select Policy", policies)
        policy_path = f"./policies/{selected_policy}"
        policy_text, policy_hash = load_policy(policy_path)

        if policy_text:
            st.markdown(f"**Policy Hash:** `{format_short_hash(policy_hash)}`")
            mod_time = Path(policy_path).stat().st_mtime
            mod_datetime = datetime.fromtimestamp(mod_time)
            st.markdown(f"**Last Modified:** {mod_datetime.strftime('%Y-%m-%d %H:%M:%S')}")

            with st.expander("View Policy"):
                st.markdown(policy_text)

        st.divider()
        
        demo_mode = st.toggle("Demo Mode", value=False, help="Load and run sample risky transcripts")

        st.divider()
        
        render_how_it_works()

    groq_client = get_groq_client()
    scanner = SafeguardScanner(
        groq_client=groq_client,
        policy_text=policy_text,
        output_path="./data/outputs_runs.jsonl",
    )

    if 'last_result' not in st.session_state:
        last_data, last_text = load_last_result_from_file()
        if last_data:
            try:
                st.session_state['last_result'] = ScanResult(**last_data)
                st.session_state['last_scanned_text'] = last_text
            except Exception:
                st.session_state['last_result'] = None
                st.session_state['last_scanned_text'] = ""
        else:
            st.session_state['last_result'] = None
            st.session_state['last_scanned_text'] = ""

    if demo_mode:
        run_demo_mode(scanner, policy_text, policy_hash)
        return

    tab1, tab2, tab3 = st.tabs(["Type", "Upload", "Record"])

    with tab1:
        st.subheader("Type or Paste Text")
        text_input = st.text_area(
            "Enter text to analyze:",
            height=300,
            placeholder="Paste or type your briefing content here...",
        )

        if st.button("Scan Text", key="scan_typed", use_container_width=True):
            if not text_input.strip():
                st.error("Please enter some text to analyze.")
            else:
                with st.spinner("Scanning with GPT-OSS-Safeguard..."):
                    try:
                        result = scanner.scan(
                            text=text_input,
                            input_mode=InputMode.TYPED,
                        )
                        st.session_state['last_result'] = result
                        st.session_state['last_scanned_text'] = text_input
                        display_scan_result(result, policy_hash, policy_text, text_input)
                    except Exception as e:
                        st.error(f"Scan failed: {e}")
                        logger.exception("Scan error")

    with tab2:
        st.subheader("Upload Document")
        uploaded_file = st.file_uploader(
            "Upload PDF or DOCX file:",
            type=["pdf", "docx"],
        )

        if uploaded_file:
            with st.spinner("Extracting text..."):
                try:
                    temp_path = f"./temp_{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    extracted_text = DocumentIngestor.extract_text(temp_path)
                    Path(temp_path).unlink()

                    st.text_area(
                        "Extracted text:",
                        value=extracted_text,
                        height=200,
                        disabled=True,
                    )

                    if st.button("Scan Document", key="scan_upload", use_container_width=True):
                        with st.spinner("Scanning with GPT-OSS-Safeguard..."):
                            try:
                                result = scanner.scan(
                                    text=extracted_text,
                                    input_mode=InputMode.UPLOAD,
                                )
                                st.session_state['last_result'] = result
                                st.session_state['last_scanned_text'] = extracted_text
                                display_scan_result(result, policy_hash, policy_text, extracted_text)
                            except Exception as e:
                                st.error(f"Scan failed: {e}")
                                logger.exception("Scan error")

                except Exception as e:
                    st.error(f"Failed to extract text: {e}")
                    logger.exception("Extraction error")

    with tab3:
        st.subheader("Record Audio")
        transcriber = get_assemblyai_transcriber()

        if not transcriber:
            st.warning(
                "AssemblyAI is not configured. Please set ASSEMBLYAI_API_KEY in .env"
            )
            st.info(
                "You can still upload a pre-recorded WAV file or use the Type tab."
            )

        duration = st.slider(
            "Recording duration (seconds):",
            min_value=5,
            max_value=180,
            value=30,
            step=5,
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Start Recording", use_container_width=True):
                try:
                    import sounddevice as sd
                    import soundfile as sf
                    import numpy as np

                    st.info(f"Recording for {duration} seconds...")
                    audio_data = sd.rec(
                        int(duration * 44100),
                        samplerate=44100,
                        channels=1,
                        dtype=np.float32,
                    )
                    sd.wait()

                    audio_path = "./temp_recording.wav"
                    sf.write(audio_path, audio_data, 44100)
                    st.success("Recording saved!")

                    if transcriber:
                        with st.spinner("Transcribing audio..."):
                            try:
                                transcript = transcriber.transcribe_file(audio_path)
                                Path(audio_path).unlink()

                                st.session_state['transcript'] = transcript

                            except Exception as e:
                                st.error(f"Transcription failed: {e}")
                                logger.exception("Transcription error")
                                if Path(audio_path).exists():
                                    Path(audio_path).unlink()

                except ImportError:
                    st.error(
                        "sounddevice and soundfile are required for recording. "
                        "Install with: pip install sounddevice soundfile"
                    )
                except Exception as e:
                    st.error(f"Recording failed: {e}")
                    logger.exception("Recording error")

        with col2:
            uploaded_audio = st.file_uploader(
                "Or upload a WAV file:",
                type=["wav"],
            )

            if uploaded_audio and transcriber:
                with st.spinner("Transcribing audio..."):
                    try:
                        temp_path = "./temp_upload.wav"
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_audio.getbuffer())

                        transcript = transcriber.transcribe_file(temp_path)
                        Path(temp_path).unlink()

                        st.session_state['transcript'] = transcript

                    except Exception as e:
                        st.error(f"Transcription failed: {e}")
                        logger.exception("Transcription error")

        if 'transcript' in st.session_state and st.session_state['transcript']:
            transcript = st.session_state['transcript']
            st.text_area(
                "Transcript:",
                value=transcript,
                height=200,
                disabled=True,
            )

            if st.button("Scan Recording", key="scan_record", use_container_width=True):
                with st.spinner("Scanning with GPT-OSS-Safeguard..."):
                    try:
                        result = scanner.scan(
                            text=transcript,
                            input_mode=InputMode.RECORD,
                        )
                        st.session_state['last_result'] = result
                        st.session_state['last_scanned_text'] = transcript
                        display_scan_result(result, policy_hash, policy_text, transcript)
                    except Exception as e:
                        st.error(f"Scan failed: {e}")
                        logger.exception("Scan error")

    if st.session_state.get('last_result'):
        st.divider()
        st.subheader("Last Scan Result (Persisted)")
        display_scan_result(
            st.session_state['last_result'],
            policy_hash,
            policy_text,
            st.session_state.get('last_scanned_text', '')
        )

    render_footer(policy_hash)


def run_demo_mode(scanner: SafeguardScanner, policy_text: str, policy_hash: str):
    """Run demo mode with sample risky transcripts."""
    st.header("Demo Mode: Batch Risk Assessment")
    st.info("This mode loads sample inputs and processes them as a batch to demonstrate the scanner capabilities.")
    
    sample_path = "./data/inputs_sample.jsonl"

    if not Path(sample_path).exists():
        st.error(f"Sample file not found: {sample_path}")
        return

    samples = read_jsonl(sample_path)
    
    risky_samples = [s for s in samples if s.get("expected_overall_risk_level", 0) >= 2]
    
    st.write(f"Found {len(risky_samples)} risky samples out of {len(samples)} total samples.")
    
    if st.button("Run Batch Scan", use_container_width=True):
        batch_results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, sample in enumerate(risky_samples):
            status_text.text(f"Processing sample {idx + 1} of {len(risky_samples)}...")
            
            try:
                text = sample.get("text", "")
                input_mode = InputMode(sample.get("input_mode", "typed"))

                result = scanner.scan(text=text, input_mode=input_mode)
                batch_results.append(result.model_dump(mode='json'))

            except Exception as e:
                logger.exception(f"Sample {idx + 1} processing failed")

            progress_bar.progress((idx + 1) / len(risky_samples))
        
        status_text.text("Batch processing complete!")
        
        st.session_state['batch_results'] = batch_results
    
    if 'batch_results' in st.session_state and st.session_state['batch_results']:
        render_batch_results(st.session_state['batch_results'], policy_text)
    
    st.divider()
    
    runs_data = read_jsonl("./data/outputs_runs.jsonl")
    if runs_data:
        st.subheader("Historical Runs Timeline")
        render_timeline_chart(runs_data[-50:])


def render_footer(policy_hash: str):
    """Render the footer with model and policy information."""
    st.divider()
    
    groq_client = get_groq_client()
    
    footer_cols = st.columns(3)
    with footer_cols[0]:
        st.caption(f"Model: {groq_client.safeguard_model}")
    with footer_cols[1]:
        st.caption(f"Policy: {format_short_hash(policy_hash)}")
    with footer_cols[2]:
        st.caption(f"Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")


if __name__ == "__main__":
    main()
