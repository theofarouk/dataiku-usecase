"""
AI Model Auditor Agent - MLOps Governance & Responsible AI
==========================================================

An agentic system that autonomously audits ML models in production to detect
risks related to performance degradation, data drift, feature instability, and
data quality issues. Generates executive-level audit reports for AI governance.

Author: AI Governance Team
Date: 2025-11-23
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
from datetime import datetime

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from mistralai import Mistral
 



# =============================================================================
# PYTHON TOOLS - Functions the agent can call to gather information
# =============================================================================

def load_run(run_id: str, data_dir: str = "data") -> Dict[str, Any]:
    """
    Tool: Load model run data from JSON file.

    This tool retrieves all information about a specific model run including
    metrics, drift analysis, data quality checks, and metadata.

    Args:
        run_id: Unique identifier for the model run (e.g., "run_42")

    Returns:
        Dictionary containing full run information

    Raises:
        FileNotFoundError: If the run file doesn't exist
    """
    file_path = Path(data_dir) / f"{run_id}.json"

    if not file_path.exists():
        raise FileNotFoundError(f"Run file not found: {file_path}")

    with open(file_path, 'r') as f:
        run_data = json.load(f)

    return run_data


def compute_risk_level(metrics: Dict, drift: Dict, data_quality: Dict) -> Tuple[str, List[str]]:
    """
    Tool: Compute overall risk level based on metrics, drift, and data quality.

    This tool analyzes multiple dimensions of model health and assigns a risk
    level (Low/Medium/High) based on predefined thresholds. It also provides
    specific reasons for the risk assessment.

    Risk Criteria:
        - High: Production accuracy drop > 10% OR drift score > 0.3 OR missing rate > 0.1
        - Medium: Production accuracy drop > 5% OR drift score > 0.15 OR missing rate > 0.05
        - Low: All metrics within acceptable ranges

    Args:
        metrics: Model performance metrics (train, val, prod)
        drift: Data drift analysis results
        data_quality: Data quality metrics

    Returns:
        Tuple of (risk_level, list_of_reasons)
    """
    reasons = []
    risk_score = 0

    # Analyze performance degradation
    if "production" in metrics and "validation" in metrics:
        prod_acc = metrics["production"].get("accuracy", 0)
        val_acc = metrics["validation"].get("accuracy", 0)
        acc_drop = val_acc - prod_acc

        if acc_drop > 0.10:
            risk_score += 3
            reasons.append(f"Critical accuracy drop: {acc_drop:.1%} (val→prod)")
        elif acc_drop > 0.05:
            risk_score += 2
            reasons.append(f"Moderate accuracy drop: {acc_drop:.1%} (val→prod)")

    # Analyze data drift
    drift_score = drift.get("global_drift_score", 0)
    if drift_score > 0.30:
        risk_score += 3
        reasons.append(f"High data drift detected: {drift_score:.2f}")
    elif drift_score > 0.15:
        risk_score += 2
        reasons.append(f"Moderate data drift detected: {drift_score:.2f}")

    # Analyze data quality
    missing_rate = data_quality.get("missing_values_rate", 0)
    if missing_rate > 0.10:
        risk_score += 2
        reasons.append(f"High missing values rate: {missing_rate:.1%}")
    elif missing_rate > 0.05:
        risk_score += 1
        reasons.append(f"Moderate missing values rate: {missing_rate:.1%}")

    # Check for schema violations
    schema_violations = data_quality.get("schema_violations", 0)
    if schema_violations > 0:
        risk_score += 1
        reasons.append(f"{schema_violations} schema violations detected")

    # Determine risk level
    if risk_score >= 5:
        risk_level = "High"
    elif risk_score >= 2:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    if not reasons:
        reasons.append("All metrics within acceptable thresholds")

    return risk_level, reasons


# =============================================================================
# LLM-POWERED REPORT GENERATION
# =============================================================================

def generate_audit_report_with_llm(
    run_info: Dict,
    risk_level: str,
    risk_reasons: List[str]
) -> str:
    """
    Generates a comprehensive audit report using Mistral AI.

    This function calls Mistral AI to analyze the model run data and generate
    a natural language report understandable by non-technical stakeholders.

    Args:
        run_info: Full run information including metrics, drift, data quality
        risk_level: Computed risk level (Low/Medium/High)
        risk_reasons: List of reasons for the risk assessment

    Returns:
        AI-generated audit report as a string

    Raises:
        ValueError: If MISTRAL_API_KEY environment variable is not set
        RuntimeError: If Mistral API call fails
    """

    # Get API key from environment variable
    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise ValueError(
            "MISTRAL_API_KEY environment variable not set. "
            "Configure it with: export MISTRAL_API_KEY=your_key"
        )

    # Initialize Mistral client (new API v1.9+)
    client = Mistral(api_key=api_key)

    # Construct the prompt for the LLM
    system_prompt = """You are an AI Governance expert and MLOps auditor. Your role is to analyze ML model performance data and generate executive-level audit reports.

Your reports should:
1. Be understandable by non-technical business stakeholders
2. Explain technical issues in plain language
3. Focus on business impact and risks
4. Provide specific, actionable recommendations
5. Use clear risk indicators (🔴 High, 🟡 Medium, 🟢 Low)

Structure your report with these sections:
- EXECUTIVE SUMMARY (model info, risk level, key findings)
- PERFORMANCE ANALYSIS (accuracy metrics, degradation trends)
- DATA DRIFT ANALYSIS (distribution shifts, drifted features)
- FEATURE-LEVEL WARNINGS (specific problematic features if any)
- DATA QUALITY ASSESSMENT (missing values, outliers, schema)
- RECOMMENDATIONS (prioritized actions based on risk level)

Keep it professional, concise, and action-oriented."""

    user_prompt = f"""Generate a comprehensive audit report for this ML model run.

MODEL RUN DATA:
{json.dumps(run_info, indent=2)}

RISK ASSESSMENT:
- Risk Level: {risk_level}
- Reasons: {', '.join(risk_reasons)}

Analyze all the data above and generate a detailed audit report following the structure defined in the system prompt."""

    # Call Mistral API (new API v1.9+)
    try:
        # Messages as dictionaries (new API format)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        response = client.chat.complete(
            model="mistral-small-latest",
            messages=messages,
            temperature=0.3,
            max_tokens=2000
        )

        # Extract the generated report
        report = response.choices[0].message.content

        # Add header and footer
        final_report = "=" * 80 + "\n"
        final_report += "AI MODEL AUDIT REPORT (Generated by Mistral AI)\n"
        final_report += "=" * 80 + "\n\n"
        final_report += report
        final_report += "\n\n" + "-" * 80 + "\n"
        final_report += f"Report generated by AI Model Auditor Agent (Powered by Mistral AI)\n"
        final_report += f"Audit completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        final_report += "=" * 80

        return final_report

    except Exception as e:
        # If API call fails, raise error with helpful message
        raise RuntimeError(f"Mistral API call failed: {str(e)}")


# =============================================================================
# AI AGENT - Orchestrates tools and reasoning
# =============================================================================

class AIModelAuditorAgent:
    """
    An AI agent that autonomously audits ML model runs in production.

    The agent follows a reasoning-action-observation loop:
    1. REASONING: Decides what information is needed
    2. ACTION: Calls appropriate tools to gather data
    3. OBSERVATION: Analyzes tool results
    4. SYNTHESIS: Uses LLM to generate comprehensive report

    This demonstrates core agentic behavior: autonomous decision-making,
    tool use, and multi-step reasoning.
    """

    def __init__(self, data_dir: str = "data", verbose: bool = True):
        """
        Initialize the AI Model Auditor Agent.

        Args:
            data_dir: Directory containing model run data
            verbose: If True, prints reasoning steps

        Note:
            Mistral AI LLM is used automatically if MISTRAL_API_KEY environment
            variable is set. Otherwise, falls back to simulated LLM.
        """
        self.data_dir = data_dir
        self.verbose = verbose
        self.thoughts = []  # Track agent's reasoning process
        self.actions = []   # Track actions taken

    def think(self, thought: str):
        """Record and optionally display agent's reasoning."""
        self.thoughts.append(thought)
        if self.verbose:
            print(f"\n💭 THOUGHT: {thought}")

    def act(self, action: str, tool_name: str):
        """Record and optionally display agent's actions."""
        self.actions.append({"action": action, "tool": tool_name})
        if self.verbose:
            print(f"🔧 ACTION: {action} [Tool: {tool_name}]")

    def observe(self, observation: str):
        """Record and optionally display agent's observations."""
        if self.verbose:
            print(f"👁️  OBSERVATION: {observation}")

    def audit_model_run(self, run_id: str) -> str:
        """
        Main agent workflow: Audit a specific model run.

        This method demonstrates the agent's reasoning cycle:
        1. Plan the audit approach
        2. Use load_run() tool to gather data
        3. Use compute_risk_level() tool to assess risks
        4. Use LLM to analyze data and generate report

        Args:
            run_id: The model run to audit

        Returns:
            Comprehensive audit report as a string
        """
        if self.verbose:
            print("\n" + "="*80)
            print(f"AI MODEL AUDITOR AGENT - Starting audit for {run_id}")
            print("="*80)

        # STEP 1: PLANNING PHASE
        self.think(
            f"I need to audit model run '{run_id}'. My goal is to assess its "
            "production health, detect risks, and provide actionable recommendations. "
            "I'll start by loading the run data."
        )

        # STEP 2: DATA GATHERING
        self.act(f"Loading run data for '{run_id}'", "load_run")
        try:
            run_info = load_run(run_id, self.data_dir)
            self.observe(
                f"Successfully loaded run data. Model: {run_info.get('model_name')}, "
                f"Version: {run_info.get('model_version')}"
            )
        except FileNotFoundError as e:
            error_msg = f"ERROR: {str(e)}"
            self.observe(error_msg)
            return error_msg

        # STEP 3: REASONING ABOUT ANALYSIS
        self.think(
            "I now have the run data. I'll compute the overall risk level by analyzing "
            "performance metrics, data drift, and data quality."
        )

        # STEP 4: RISK ASSESSMENT
        self.act("Computing overall risk level", "compute_risk_level")
        risk_level, risk_reasons = compute_risk_level(
            run_info.get("metrics", {}),
            run_info.get("data_drift", {}),
            run_info.get("data_quality", {})
        )
        self.observe(f"Risk level determined: {risk_level}. {len(risk_reasons)} reasons identified.")

        # STEP 5: SYNTHESIS WITH LLM
        self.think(
            "Now I'll use an LLM to analyze all the run data and generate a comprehensive, "
            "executive-level audit report that explains the technical issues in business terms."
        )

        self.act("Generating audit report with LLM", "generate_audit_report_with_llm")
        audit_report = generate_audit_report_with_llm(
            run_info,
            risk_level,
            risk_reasons
        )

        self.observe("Audit report generated successfully")

        if self.verbose:
            print("\n" + "="*80)
            print("AGENT WORKFLOW COMPLETE")
            print(f"Total thoughts: {len(self.thoughts)}")
            print(f"Total actions: {len(self.actions)}")
            print("="*80 + "\n")

        return audit_report


# =============================================================================
# CLI INTERFACE
# =============================================================================

def main():
    """Command-line interface for the AI Model Auditor Agent."""
    parser = argparse.ArgumentParser(
        description="AI Model Auditor Agent - Automated MLOps Governance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Powered with Mistral
Available runs:
  run_42  - Credit risk classifier (High risk scenario)
  run_78  - Customer churn predictor (Medium risk scenario)
  run_101 - Fraud detection model (Low risk scenario)
        """
    )

    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Model run ID to audit (e.g., 'run_42')"
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress agent reasoning output (only show final report)"
    )

    args = parser.parse_args()

    # Initialize and run agent (Mistral AI used automatically if MISTRAL_API_KEY env var is set)
    agent = AIModelAuditorAgent(
        data_dir="data",
        verbose=not args.quiet
    )

    # Perform audit
    report = agent.audit_model_run(args.run_id)

    # Display report
    print("\n")
    print(report)


if __name__ == "__main__":
    main()
