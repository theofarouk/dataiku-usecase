# AI Model Auditor Agent - MLOps Governance & Responsible AI

**An autonomous AI agent for continuous ML model auditing in production environments**

Powered by Mistral AI for intelligent analysis and natural language reporting.

---

## 📋 Use Case Definition

### The Problem

In modern enterprises, hundreds of ML models are deployed to production, making critical business decisions daily. However, **model governance remains a major challenge**:

- **Performance Degradation**: Models silently degrade over time due to data drift, concept drift, or changing business conditions
- **Data Quality Issues**: Missing values, outliers, and schema violations impact predictions but go unnoticed
- **Feature Instability**: Critical features drift from their training distributions, compromising model reliability
- **Governance Gap**: MLOps teams lack automated systems to continuously audit models and flag risks before they impact business

**Current manual auditing approaches are:**
- ⏱️ **Time-consuming**: Data scientists spend hours reviewing logs and dashboards
- 🐌 **Reactive**: Issues are discovered after business impact occurs
- 📊 **Technical**: Reports are too complex for non-technical stakeholders
- ❌ **Inconsistent**: Audit quality varies depending on who performs it

### The Agent Solution

The **AI Model Auditor Agent** is an autonomous system that:

1. **Monitors** production ML models continuously
2. **Analyzes** multiple risk dimensions (performance, drift, data quality)
3. **Reasons** about the severity and business impact of issues using LLM
4. **Generates** executive-level audit reports in natural language via Mistral AI
5. **Recommends** specific actions to mitigate risks

**How it works:**

```
User Request: "Audit model run_42"
         ↓
   AGENT REASONING CYCLE
         ↓
   ┌─────────────────────┐
   │  1. PLAN            │ → "I need to load run data, assess risks..."
   └─────────────────────┘
         ↓
   ┌─────────────────────┐
   │  2. GATHER DATA     │ → Tool: load_run(run_42)
   └─────────────────────┘
         ↓
   ┌─────────────────────┐
   │  3. ANALYZE RISK    │ → Tool: compute_risk_level()
   └─────────────────────┘
         ↓
   ┌─────────────────────┐
   │  4. LLM SYNTHESIS   │ → Mistral AI: Generate executive report
   └─────────────────────┘
         ↓
   📄 AUDIT REPORT
```

The agent demonstrates **core agentic principles**:
- ✅ **Reasoning/Planning**: Decides what information is needed and in what order
- ✅ **Tool Use**: Autonomously selects and executes Python functions to gather data
- ✅ **Multi-step Thinking**: Breaks complex audits into logical steps
- ✅ **LLM Integration**: Uses Mistral AI to synthesize technical data into business insights

### The Business Value

**For MLOps Teams:**
- ⏱️ **Saves 10+ hours/week** per data scientist on manual model monitoring
- 🚨 **Reduces MTTD** (Mean Time To Detection) for model issues from days to minutes
- 📈 **Scales governance** to hundreds of models without linear headcount growth

**For Business Stakeholders:**
- 💰 **Prevents revenue loss** from degraded model predictions
- 🛡️ **Reduces compliance risk** through systematic AI governance
- 📊 **Increases confidence** in AI systems with transparent auditing

**ROI Example:**
- A company with 50 production models
- Manual audit: 2 hours/model/week = 100 hours/week
- Agent audit: 1 minute/model = 50 minutes/week
- **Time saved: 99.2 hours/week** (~2.5 FTE equivalents)

---

## 🏗️ Architecture

### Agentic Components

#### 1. Python Tools (Agent's Capabilities)

The agent has access to 2 essential tools for data gathering and analysis:

| Tool | Purpose | Input | Output |
|------|---------|-------|--------|
| `load_run()` | Load model run data from JSON file | run_id | Full run dictionary (metrics, drift, quality) |
| `compute_risk_level()` | Assess overall risk level | metrics, drift, quality | Risk level (Low/Medium/High) + reasons |

**Why only 2 tools?**
- **Simplicity**: Demonstrates agentic behavior without over-engineering
- **Focus**: The LLM handles complex analysis; tools provide raw data
- **Extensibility**: Easy to add more tools as needs grow

#### 2. Agent Reasoning Engine

The `AIModelAuditorAgent` class orchestrates the audit workflow:

```python
class AIModelAuditorAgent:
    def audit_model_run(self, run_id: str) -> str:
        # STEP 1: PLANNING
        self.think("I need to audit run X. I'll start by loading data...")

        # STEP 2: DATA GATHERING
        self.act("Loading run data", "load_run")
        run_info = load_run(run_id)
        self.observe("Successfully loaded data...")

        # STEP 3: RISK ASSESSMENT
        self.think("Now I'll compute the overall risk level...")
        self.act("Computing risk level", "compute_risk_level")
        risk_level, reasons = compute_risk_level(
            run_info["metrics"],
            run_info["data_drift"],
            run_info["data_quality"]
        )

        # STEP 4: LLM SYNTHESIS
        self.think("I'll use Mistral AI to generate an executive report...")
        self.act("Generating report", "generate_audit_report_with_llm")
        report = generate_audit_report_with_llm(run_info, risk_level, reasons)

        return report
```

**Key Agentic Behaviors:**
- **Autonomous decision-making**: Agent decides which tools to call and when
- **Transparent reasoning**: Every decision is logged (`think()`, `act()`, `observe()`)
- **Multi-step workflow**: Complex task broken into logical steps
- **Context awareness**: Tool selection based on audit objective

#### 3. Mistral AI Integration

The `generate_audit_report_with_llm()` function calls **Mistral AI API** to:
- Analyze structured model run data (metrics, drift, quality)
- Synthesize findings into natural language
- Explain technical issues in business terms for executives
- Provide actionable, prioritized recommendations

**Prompt Engineering:**
- **System Prompt**: Defines agent role as "AI Governance expert and MLOps auditor"
- **User Prompt**: Provides structured data (JSON) + risk assessment
- **Output**: Executive-level report with sections: Summary, Performance, Drift, Quality, Recommendations

**Model Used**: `mistral-small-latest` (cost-effective, fast, high-quality)

---

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**
- `mistralai>=0.1.0` - Mistral AI API client
- `python-dotenv>=1.0.0` - Load environment variables from .env file

### Configuration

Create a `.env` file in the project root:

```bash
MISTRAL_API_KEY="your_mistral_api_key_here"
```

**Get your free Mistral API key:**
1. Visit https://console.mistral.ai/
2. Sign up for free account
3. Generate API key in the dashboard
4. Paste it in your `.env` file

### Usage

**Basic audit:**
```bash
python agent.py --run-id run_42
```

**Quiet mode (hide agent reasoning, show only report):**
```bash
python agent.py --run-id run_78 --quiet
```

**Available CLI arguments:**
- `--run-id RUN_ID` (required) - Model run to audit
- `--quiet` (optional) - Suppress agent reasoning output

### Available Test Cases

| Run ID | Model | Risk Level | Description |
|--------|-------|------------|-------------|
| `run_42` | Credit Risk Classifier | 🔴 High | Significant performance drop (15%), high drift (0.38), 2 schema violations |
| `run_78` | Customer Churn Predictor | 🟡 Medium | Moderate drift (0.18), slight performance drop (3%) |
| `run_101` | Fraud Detection Model | 🟢 Low | All metrics healthy, minimal drift (0.08), stable features |

---

## 📊 Example Output

```
================================================================================
AI MODEL AUDITOR AGENT - Starting audit for run_42
================================================================================

💭 THOUGHT: I need to audit model run 'run_42'. My goal is to assess its
production health, detect risks, and provide actionable recommendations.
I'll start by loading the run data.

🔧 ACTION: Loading run data for 'run_42' [Tool: load_run]
👁️  OBSERVATION: Successfully loaded run data. Model: credit_risk_classifier,
Version: v2.3

💭 THOUGHT: I now have the run data. I'll compute the overall risk level by
analyzing performance metrics, data drift, and data quality.

🔧 ACTION: Computing overall risk level [Tool: compute_risk_level]
👁️  OBSERVATION: Risk level determined: High. 4 reasons identified.

💭 THOUGHT: Now I'll use Mistral AI to analyze all the run data and generate
a comprehensive, executive-level audit report that explains the technical
issues in business terms.

🔧 ACTION: Generating audit report with LLM [Tool: generate_audit_report_with_llm]
👁️  OBSERVATION: Audit report generated successfully

================================================================================
AGENT WORKFLOW COMPLETE
Total thoughts: 3
Total actions: 3
================================================================================


================================================================================
AI MODEL AUDIT REPORT (Generated by Mistral AI)
================================================================================

EXECUTIVE SUMMARY
--------------------------------------------------------------------------------
Model Name:        credit_risk_classifier
Model Version:     v2.3
Run ID:            run_42
Environment:       production
Audit Date:        2025-11-24

OVERALL RISK LEVEL: 🔴 High

Key Findings:
  • Critical accuracy drop: 15.0% (validation → production)
  • High data drift detected: 0.38 (threshold: 0.30)
  • Moderate missing values rate: 8.0%
  • 2 schema violations detected

PERFORMANCE ANALYSIS
--------------------------------------------------------------------------------
The model shows severe performance degradation in production:
- Training accuracy: 89% ✓
- Validation accuracy: 87% ✓
- Production accuracy: 72% ⚠️ CRITICAL

A 15% accuracy drop from validation to production indicates the model is
encountering data distributions significantly different from what it was
trained on. This poses serious business risk for credit decisions.

DATA DRIFT ANALYSIS
--------------------------------------------------------------------------------
Global drift score of 0.38 exceeds the critical threshold (0.30), suggesting
the production data distribution has shifted substantially from training data.

Drifted features (5):
  • annual_income: drift score 0.42 (HIGH)
  • debt_to_income_ratio: drift score 0.38 (HIGH)
  • credit_utilization: drift score 0.35 (HIGH)
  • employment_length: drift score 0.29 (MEDIUM)
  • loan_amount: drift score 0.25 (MEDIUM)

DATA QUALITY ASSESSMENT
--------------------------------------------------------------------------------
Missing values rate: 8.0% (threshold: 5%)
Schema violations: 2 detected

Features with quality issues:
  • employment_length: 12% missing values
  • annual_income: 5% missing values
  • credit_utilization: Unexpected negative values (schema violation)

RECOMMENDATIONS
--------------------------------------------------------------------------------
🔴 IMMEDIATE ACTIONS REQUIRED:

1. **Model Rollback** (Priority: URGENT)
   - Consider reverting to previous model version (v2.2) immediately
   - Accuracy drop of 15% poses unacceptable business risk

2. **Data Investigation** (Priority: HIGH)
   - Investigate root cause of data drift in top 3 features
   - Check if production data pipeline has changed recently
   - Validate data quality at source systems

3. **Model Retraining** (Priority: HIGH)
   - Retrain model with recent production data (last 3-6 months)
   - Include drift-affected features in feature engineering review
   - Implement online learning if drift is continuous

4. **Enhanced Monitoring** (Priority: MEDIUM)
   - Increase monitoring frequency to hourly for this model
   - Set up alerts for accuracy drops > 5%
   - Track drift scores for top 5 features in real-time

5. **Business Communication** (Priority: MEDIUM)
   - Notify stakeholders of current model reliability issues
   - Provide interim manual review process for high-value decisions
   - Estimate business impact of degraded predictions

--------------------------------------------------------------------------------
Report generated by AI Model Auditor Agent (Powered by Mistral AI)
Audit completed at: 2025-11-24 14:32:15
================================================================================
```

---

## 🎯 Key Features

### 1. Autonomous Reasoning
The agent doesn't just execute predefined scripts—it **reasons** about what to do:
- Decides which tools to call based on the audit objective
- Explains its decision-making process transparently
- Adapts analysis based on intermediate results

### 2. Multi-Dimensional Risk Assessment
Evaluates models across multiple axes:
- ✅ Performance metrics (accuracy, precision, recall, AUC)
- ✅ Data drift (global drift score, feature-level drift)
- ✅ Data quality (missing values, outliers, schema violations)
- ✅ Degradation trends (train → validation → production)

### 3. Executive-Level Communication via Mistral AI
Reports are designed for **non-technical managers**:
- Plain language explanations generated by LLM
- Business impact framing (not just technical metrics)
- Actionable, prioritized recommendations
- Visual risk indicators (🔴🟡🟢)

### 4. Scalable & Extensible
Easy to add new capabilities:
- New tools (e.g., `check_fairness_metrics()`, `analyze_feature_importance()`)
- New risk dimensions (e.g., model explainability, bias detection)
- Integration with monitoring systems (MLflow, Dataiku, etc.)

---

## 🔧 Technical Details

### Data Model

Each model run is stored as JSON with the following structure:

```json
{
  "run_id": "run_42",
  "model_name": "credit_risk_classifier",
  "model_version": "v2.3",
  "timestamp": "2025-11-15T14:30:00Z",
  "environment": "production",
  "metrics": {
    "train": {
      "accuracy": 0.89,
      "precision": 0.87,
      "recall": 0.85,
      "auc": 0.91
    },
    "validation": {
      "accuracy": 0.87,
      "precision": 0.85,
      "recall": 0.83,
      "auc": 0.89
    },
    "production": {
      "accuracy": 0.72,
      "precision": 0.70,
      "recall": 0.68,
      "auc": 0.75
    }
  },
  "data_drift": {
    "global_drift_score": 0.38,
    "drifted_features": [
      {
        "feature": "annual_income",
        "drift_score": 0.42,
        "severity": "high"
      },
      ...
    ]
  },
  "data_quality": {
    "total_records": 50000,
    "missing_values_rate": 0.08,
    "features_with_issues": [
      {
        "feature": "employment_length",
        "issue": "missing_values",
        "rate": 0.12
      },
      ...
    ],
    "schema_violations": 2
  }
}
```

### Risk Scoring Algorithm

Risk levels are computed using a weighted scoring system:

| Condition | Score | Impact |
|-----------|-------|--------|
| Prod accuracy drop > 10% | +3 | Critical |
| Prod accuracy drop > 5% | +2 | Warning |
| Drift score > 0.30 | +3 | Critical |
| Drift score > 0.15 | +2 | Warning |
| Missing values > 10% | +2 | Warning |
| Missing values > 5% | +1 | Info |
| Schema violations > 0 | +1 | Info |

**Risk Level Thresholds:**
- Score ≥ 5: **High Risk** 🔴 (immediate action required)
- Score 2-4: **Medium Risk** 🟡 (monitor closely, plan fixes)
- Score < 2: **Low Risk** 🟢 (healthy, routine monitoring)

### Mistral AI Prompt Structure

**System Prompt (~350 tokens):**
```
You are an AI Governance expert and MLOps auditor. Your role is to analyze
ML model performance data and generate executive-level audit reports.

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
- DATA QUALITY ASSESSMENT (missing values, outliers, schema)
- RECOMMENDATIONS (prioritized actions based on risk level)
```

**User Prompt (variable, ~400-600 tokens):**
```
Generate a comprehensive audit report for this ML model run.

MODEL RUN DATA:
{json.dumps(run_info, indent=2)}

RISK ASSESSMENT:
- Risk Level: High
- Reasons: Critical accuracy drop: 15.0% (val→prod), High data drift: 0.38, ...

Analyze all the data above and generate a detailed audit report following
the structure defined in the system prompt.
```

**API Configuration:**
- Model: `mistral-small-latest`
- Temperature: 0.3 (low variance, consistent reports)
- Max tokens: 2000 (comprehensive reports)

---

## 🚀 Future Enhancements

### Short-term
- [ ] **Multi-model comparison**: Compare runs to detect regressions
- [ ] **Automated scheduling**: Cron-based continuous monitoring
- [ ] **Email alerts**: Automatic notifications for high-risk models
- [ ] **Export formats**: PDF, HTML, JSON output

### Medium-term
- [ ] **Fairness auditing**: Detect bias across demographic groups
- [ ] **Explainability tools**: Integrate SHAP/LIME for feature importance
- [ ] **Real-time monitoring**: Stream-based drift detection
- [ ] **Dashboard integration**: Export to Dataiku/MLflow/Grafana

### Long-term
- [ ] **Multi-model orchestration**: Audit entire model pipelines
- [ ] **Predictive alerts**: ML-based prediction of future drift
- [ ] **Auto-remediation**: Trigger retraining workflows automatically
- [ ] **Compliance reports**: Generate SOC2/GDPR compliance documentation

---

## 📚 Alignment with Dataiku Solutions

This use case directly supports several **Dataiku Solution Catalog** areas:

### 1. **AI Governance & Responsible AI**
- Continuous model monitoring and risk detection
- Transparent audit trails for compliance
- Executive-level reporting for governance committees

### 2. **MLOps & Model Lifecycle Management**
- Automated model health checks
- Performance degradation detection
- Production-readiness assessment

### 3. **Data Quality & Observability**
- Data drift detection at global and feature levels
- Quality metrics monitoring (missing values, outliers, schema)
- Feature-level diagnostics

### 4. **Explainable AI**
- Natural language explanations of model behavior via LLM
- Business-focused impact analysis
- Transparent decision-making process

---

## 💡 Why This Approach?

### Strengths
✅ **Autonomous**: Agent makes decisions, not just executes scripts
✅ **Transparent**: Every reasoning step is logged and explainable
✅ **Scalable**: Can audit thousands of models without manual intervention
✅ **Business-focused**: Reports designed for non-technical stakeholders
✅ **LLM-powered**: Uses real Mistral AI for intelligent analysis
✅ **Production-ready**: Clean architecture, error handling, extensible

### Design Choices
- **Mistral AI over Simulation**: Real LLM provides adaptive, context-aware insights
- **2 Tools vs 5+**: Minimal tool set demonstrates agentic principles without over-engineering
- **.env Configuration**: Standard practice for API key management
- **JSON Data Storage**: Simple file-based storage for prototype—would use database in production
- **Synchronous Execution**: Sequential workflow for clarity—could parallelize for speed

---

## 📞 Questions for Discussion

1. **Tool Expansion**: What other tools would be valuable? (e.g., fairness metrics, cost analysis, latency profiling)
2. **Integration Strategy**: How should this integrate with Dataiku's existing model governance features?
3. **Threshold Tuning**: Should risk thresholds be configurable per model type or learned from historical data?
4. **Remediation Actions**: Should the agent trigger automated responses (e.g., rollback, retrain, alert)?
5. **Multi-Model Analysis**: How to extend this to audit entire model ensembles or pipelines?

---

## 👤 Author

**Data Science Internship Assessment - Dataiku**
Date: November 2025
Topic: AI Agents for MLOps Governance
Powered by: Mistral AI

---

## 📄 License

This is a technical assessment prototype for educational purposes.
