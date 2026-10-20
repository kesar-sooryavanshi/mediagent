# Clinix — MediAgent Clinical AI Triage & Multi-Agent Decision Support Platform

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi)
![React](https://img.shields.io/badge/React-19-61DAFB.svg?logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6.svg?logo=typescript)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-v4-38B2AC.svg?logo=tailwind-css)

**Clinix (MediAgent)** is an enterprise-grade clinical decision support and patient triage prototype designed for emergency departments and acute care intake. Powered by a collaborative **6-agent AI architecture** with **Human-in-the-Loop (HITL)** governance, verifiable RAG citations, and strict safety guardrails.

---

## 🌟 Key Architecture & Capabilities

### 1. Collaborative 6-Agent Triage Pipeline
1. **Agent A (Intake & Fact Extraction)**: Parses free-text symptoms, demographics, and vital signs into standardized clinical features and flags missing critical values.
2. **Agent B (Clinical Risk & ESI Stratification)**: Computes risk factors and stratifies into Emergency Severity Index (ESI Levels 1–5).
3. **Agent C (Medical Evidence Retrieval)**: Grounded RAG search across the Emergency Severity Index handbook and evidence corpus with strict citation matching.
4. **Agent D (Safety & Contraindication Auditor)**: Screens red flags, acute cardiac/respiratory danger, pediatric/geriatric vulnerabilities, and medication contraindications.
5. **Agent E (Triage & Report Formulation)**: Synthesizes structured clinical assessments, differential diagnoses, and disposition recommendations.
6. **Agent F (Clinical Critic & Verification)**: Audits rationale consistency, verifies claims against retrieved evidence, and assigns verification trust scores.

### 2. Human-in-the-Loop (HITL) Review
- Dedicated clinician review interface for attending physicians and triage nurses.
- Actionable decision workflows: **Approve**, **Modify**, **Reject**, or **Override ESI Level** with mandatory audit trails.
- All actions are immutably logged in the Audit Registry.

### 3. Scientific Benchmark & Evaluation Lab
- In-memory benchmark comparison against 6 algorithmic baselines (Rules-Only, Single LLM, RAG-augmented, Multi-Agent, Multi-Agent + Critic, and Full Hybrid Pipeline).
- Evaluates exact match accuracy, under-triage rate, over-triage rate, high-risk sensitivity, and mean latency across the 60-vignette ESI test dataset.

### 4. Ten Dedicated Frontend Workspaces
- **Overview Dashboard**: High-level census, pending reviews, ESI distribution, and active agent health.
- **Patient Intake Workspace**: 5-step clinical intake wizard with pre-loaded emergency vignettes (ACS, Sepsis, Asthma, Minor Trauma).
- **AI Multi-Agent Assessment Hub**: Real-time execution monitor with agent-by-agent step inspection, confidence gauges, and timing breakdowns.
- **Medical Evidence Corpus**: Interactive search across clinical guidelines with passage snippets.
- **Clinical Reports Management**: Detailed diagnostic summaries, cited literature, safety findings, and print/export readiness.
- **Clinician Review Workspace**: Human-in-the-loop validation queue.
- **Agent Activity Timeline**: Transparent audit log of every LLM and tool invocation.
- **Research & Evaluation Lab**: Interactive benchmark comparisons and metrics visualizer.
- **Case History & Registry**: Full audit trail of past admissions.
- **Settings & Integration Health**: Connectivity and telemetry status for LLM, vector store, and database.

---

## 📂 Project Structure

```
clinix/
├── backend/
│   ├── app/
│   │   ├── agents/          # Specialized AI agents (A-F)
│   │   ├── api/             # FastAPI REST endpoints
│   │   ├── core/            # Config, database setup, prompts
│   │   ├── models/          # SQLAlchemy database models
│   │   ├── retrieval/       # TF-IDF RAG vector search & clinical guidelines
│   │   ├── schemas/         # Pydantic v2 schemas
│   │   ├── services/        # Business logic & orchestrator
│   │   ├── tests/           # Pytest test suite
│   │   └── workflows/       # Multi-agent state graph & coordination
│   ├── mediagent.db         # SQLite database
│   ├── requirements.txt     # Python backend dependencies
│   └── main.py              # Application entry point
├── frontend/
│   ├── src/
│   │   ├── components/      # Sidebar, Header, UI widgets
│   │   ├── pages/           # 10 dedicated platform pages
│   │   ├── services/        # Axios/Fetch API client
│   │   ├── types/           # TypeScript interfaces
│   │   ├── App.tsx          # Main application orchestrator
│   │   └── index.css        # Tailwind styling & design tokens
│   ├── package.json         # Frontend dependencies & scripts
│   └── vite.config.ts       # Vite build configuration
├── start_all.bat            # One-click Windows startup script
├── run_backend.bat          # Backend startup script
├── run_frontend.bat         # Frontend startup script
├── .env.example             # Example environment configuration
└── README.md                # Platform documentation
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Python**: 3.11+ (Python 3.12 / 3.14 tested)
- **Node.js**: v18+ (Node 20+ recommended)
- **Git** (optional)

### 1. Backend Setup
```bash
# Navigate to the backend directory
cd backend

# Create and activate virtual environment (if not already created)
python -m venv ../venv
..\venv\Scripts\activate      # Windows
# source ../venv/bin/activate # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Run backend tests
python -m pytest

# Start the FastAPI server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
The FastAPI backend will start at: `http://127.0.0.1:8000`
Interactive Swagger API Documentation: `http://127.0.0.1:8000/docs`

### 2. Frontend Setup
```bash
# Open a new terminal and navigate to the frontend directory
cd frontend

# Install node dependencies
npm install

# Start the development server
npm run dev
```
The web application will be live at: `http://localhost:3000`

---

## 🧪 Testing & Validation

### Backend Tests
```bash
cd backend
..\venv\Scripts\python.exe -m pytest
```
*Expected: 7 passed unit tests covering API health, case intake, multi-agent assessment, reports, and reviews.*

### Frontend Production Build
```bash
cd frontend
npm run build
```
*Expected: Clean compilation with TypeScript and Vite bundler.*

---

## 🛡️ Clinical Disclaimer & Ethics Notice
MediAgent is a clinical research and decision-support prototype. It is **not** an FDA-cleared diagnostic device and should **never** be used as an autonomous medical substitute. Final triage and treatment decisions must always be made by a licensed healthcare professional.
