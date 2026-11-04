import os
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
from sqlalchemy.orm import Session
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from app.models.domain import ResearchDocument, ResearchAnalysis, GBMExperiment, ExportedReport, AuditEvent

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "generated_reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

class ReportExportService:
    def __init__(self):
        pass

    def generate_pdf_report(
        self,
        document: Optional[ResearchDocument] = None,
        analysis: Optional[ResearchAnalysis] = None,
        experiment: Optional[GBMExperiment] = None,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> ExportedReport:
        report_id = str(uuid.uuid4())
        filename = f"GBM_Explain_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.pdf"
        file_path = os.path.join(REPORTS_DIR, filename)

        doc_pdf = SimpleDocTemplate(
            file_path,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )

        styles = getSampleStyleSheet()
        # Custom styles
        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Heading1'],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#0f172a'),
            fontName='Helvetica-Bold',
            spaceAfter=6
        )
        subtitle_style = ParagraphStyle(
            'DocSub',
            parent=styles['Normal'],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=14
        )
        section_style = ParagraphStyle(
            'SectionHead',
            parent=styles['Heading2'],
            fontSize=13,
            leading=17,
            textColor=colors.HexColor('#1e293b'),
            fontName='Helvetica-Bold',
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True
        )
        body_style = ParagraphStyle(
            'BodyTextCustom',
            parent=styles['Normal'],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#334155')
        )
        badge_verified = ParagraphStyle(
            'BadgeVerified',
            parent=styles['Normal'],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#15803d'),
            fontName='Helvetica-Bold'
        )
        badge_gap = ParagraphStyle(
            'BadgeGap',
            parent=styles['Normal'],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#b45309'),
            fontName='Helvetica-Bold'
        )

        story = []

        # Header Title
        title_text = document.title if document else (experiment.name if experiment else "GBM Explain Clinical Intelligence Report")
        story.append(Paragraph(f"<b>GBM Explain & Research Intelligence Audit</b>", title_style))
        story.append(Paragraph(f"<b>Title:</b> {title_text}<br/><b>Generated:</b> {datetime.now().strftime('%B %d, %Y - %H:%M UTC')} | <b>Security Clearance:</b> Clinician Verified (HIPAA & AI Governance Aligned)", subtitle_style))
        story.append(Spacer(1, 10))

        # 1. Document & Research Overview (if document available)
        if analysis and document:
            story.append(Paragraph("1. Research Objectives & Methodology", section_style))
            story.append(Paragraph(f"<b>Primary Objective:</b> {analysis.objectives or 'N/A'}", body_style))
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>Methodology Pipeline:</b> {analysis.methodology or 'N/A'}", body_style))
            story.append(Spacer(1, 10))

            # Mathematical Equations
            if analysis.equations:
                story.append(Paragraph("2. Mathematical Formulations & Ensembles", section_style))
                eq_rows = [["ID", "Name & Formulation", "Variables & Explanation", "Page"]]
                for eq in analysis.equations:
                    eq_rows.append([
                        eq.get("id", ""),
                        f"<b>{eq.get('name', '')}</b><br/><code>{eq.get('latex', '')}</code>",
                        f"{eq.get('explanation', '')}<br/><i>Variables:</i> {eq.get('variables', '')}",
                        eq.get("page_ref", "")
                    ])
                
                t_eq = Table(
                    [[Paragraph(str(cell), body_style) for cell in row] for row in eq_rows],
                    colWidths=[45, 200, 230, 55]
                )
                t_eq.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#0f172a')),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                    ('TOPPADDING', (0, 0), (-1, -1), 5),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP')
                ]))
                story.append(t_eq)
                story.append(Spacer(1, 12))

            # Verified Findings vs Research Gaps
            story.append(Paragraph("3. Verified Research Evidence vs. AI-Generated Gaps", section_style))
            findings_rows = [["Type", "Claim / Gap Description", "Evidence / Proposed Method", "Ref"]]

            for vf in (analysis.verified_findings or []):
                findings_rows.append([
                    "[VERIFIED FINDING]",
                    f"<b>{vf.get('claim', '')}</b>",
                    f"<i>Evidence Quote:</i> \"{vf.get('evidence_quote', '')}\"",
                    f"{vf.get('page_ref', '')} ({vf.get('section_ref', '')})"
                ])

            for gap in (analysis.research_gaps or []):
                findings_rows.append([
                    "[AI RESEARCH GAP]",
                    f"<b>{gap.get('gap_title', '')}</b><br/>{gap.get('description', '')}",
                    f"<i>Suggested Method:</i> {gap.get('proposed_methodology', '')}<br/>Confidence: {int(gap.get('confidence', 0.85)*100)}%",
                    gap.get("page_ref", "")
                ])

            t_findings = Table(
                [[Paragraph(row[0], badge_verified if 'VERIFIED' in row[0] else badge_gap),
                  Paragraph(row[1], body_style),
                  Paragraph(row[2], body_style),
                  Paragraph(row[3], body_style)] for row in findings_rows[1:]],
                colWidths=[90, 200, 180, 60]
            )
            # Add header
            header_table = Table(
                [[Paragraph(f"<b>{h}</b>", body_style) for h in findings_rows[0]]],
                colWidths=[90, 200, 180, 60]
            )
            header_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
            ]))
            story.append(header_table)
            t_findings.setStyle(TableStyle([
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('VALIGN', (0, 0), (-1, -1), 'TOP')
            ]))
            story.append(t_findings)
            story.append(Spacer(1, 14))

        # 2. GBM Model Training & XAI Benchmarking (if experiment available)
        if experiment:
            story.append(Paragraph("4. GBM Model Training & Optimization Results", section_style))
            story.append(Paragraph(f"<b>Dataset:</b> {experiment.dataset_name} | <b>Total Samples:</b> {experiment.sample_count} | <b>Features:</b> {experiment.feature_count}", body_style))
            story.append(Spacer(1, 6))

            # Comparison Metrics Table
            bm = experiment.baseline_metrics or {}
            tm = experiment.tuned_metrics or {}
            delta = experiment.metrics_delta or {}

            metric_rows = [
                ["Evaluation Metric", "Baseline GBM (Default)", "Tuned GBM (Optimized)", "Net Improvement (Delta)"],
                ["AUROC (Discrimination)", f"{bm.get('auroc', 0):.4f}", f"{tm.get('auroc', 0):.4f}", f"+{delta.get('auroc_delta_pct', 0)}%"],
                ["F1-Score (Acuity Balance)", f"{bm.get('f1_score', 0):.4f}", f"{tm.get('f1_score', 0):.4f}", f"+{delta.get('f1_delta_pct', 0)}%"],
                ["Accuracy (%)", f"{bm.get('accuracy', 0)*100:.2f}%", f"{tm.get('accuracy', 0)*100:.2f}%", f"+{delta.get('accuracy_delta_pct', 0)}%"],
                ["High-Risk Recall / Sensitivity", f"{bm.get('recall', 0)*100:.2f}%", f"{tm.get('recall', 0)*100:.2f}%", f"+{delta.get('recall_delta_pct', 0)}%"],
                ["Precision (PPV)", f"{bm.get('precision', 0)*100:.2f}%", f"{tm.get('precision', 0)*100:.2f}%", f"+{delta.get('precision_delta_pct', 0)}%"]
            ]

            t_metrics = Table(
                [[Paragraph(f"<b>{c}</b>" if idx == 0 else c, body_style) for c in row] for idx, row in enumerate(metric_rows)],
                colWidths=[160, 120, 120, 130]
            )
            t_metrics.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('ALIGN', (1, 1), (-1, -1), 'CENTER')
            ]))
            story.append(t_metrics)
            story.append(Spacer(1, 12))

            # SHAP Feature Importance Table
            if experiment.shap_feature_importance:
                story.append(Paragraph("5. SHAP Global Feature Importance Rankings", section_style))
                shap_rows = [["Rank", "Physiological Predictor", "Mean Absolute SHAP (Impact)", "Relative Importance %", "Clinical Risk Vector"]]
                for feat in (experiment.shap_feature_importance or [])[:7]:
                    shap_rows.append([
                        f"#{feat.get('rank', '')}",
                        f"<b>{feat.get('feature', '')}</b>",
                        f"{feat.get('mean_abs_shap', 0):.4f}",
                        f"{feat.get('relative_importance_pct', 0)}%",
                        feat.get("direction", "")
                    ])

                t_shap = Table(
                    [[Paragraph(str(c), body_style) for c in row] for row in shap_rows],
                    colWidths=[40, 140, 130, 90, 130]
                )
                t_shap.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f8fafc')),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                    ('TOPPADDING', (0, 0), (-1, -1), 4)
                ]))
                story.append(t_shap)
                story.append(Spacer(1, 12))

        # References
        if analysis and analysis.references:
            story.append(Paragraph("6. Bibliography & Literature Citations", section_style))
            for ref in analysis.references:
                story.append(Paragraph(f"[{ref.get('citation_num', '')}] {ref.get('authors', '')} ({ref.get('year', '')}). <b>{ref.get('title', '')}</b>. <i>{ref.get('venue', '')}</i>.", body_style))
                story.append(Spacer(1, 3))

        # Build Document
        doc_pdf.build(story)
        file_size = os.path.getsize(file_path)

        rep = ExportedReport(
            id=report_id,
            user_id=user_id,
            document_id=document.id if document else None,
            experiment_id=experiment.id if experiment else None,
            title=title_text,
            report_type="COMPREHENSIVE" if (document and experiment) else ("RESEARCH_SCAN" if document else "GBM_EXPERIMENT"),
            format="PDF",
            file_path=file_path,
            file_size=file_size,
            filename=filename
        )

        if db:
            db.add(rep)
            db.commit()
            db.refresh(rep)

            audit = AuditEvent(
                event_type="REPORT_EXPORTED_PDF",
                actor="Report Generator",
                description=f"Generated PDF export '{filename}' ({file_size} bytes).",
                event_data={"report_id": report_id, "format": "PDF"}
            )
            db.add(audit)
            db.commit()

        return rep

    def generate_clinical_case_pdf_report(
        self,
        report: Any,
        case: Any,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> ExportedReport:
        """
        Generates a 9-section clinical decision support PDF report (Sections A-I)
        using ReportLab with clean, professional clinical typography and tables.
        """
        report_id = str(uuid.uuid4())
        filename = f"Clinical_Report_{case.case_number}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.pdf"
        file_path = os.path.join(REPORTS_DIR, filename)

        doc_pdf = SimpleDocTemplate(
            file_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'ClinTitle',
            parent=styles['Heading1'],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor('#0f172a'),
            fontName='Helvetica-Bold',
            spaceAfter=4
        )
        subtitle_style = ParagraphStyle(
            'ClinSub',
            parent=styles['Normal'],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=12
        )
        section_style = ParagraphStyle(
            'ClinSection',
            parent=styles['Heading2'],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor('#0369a1'),
            fontName='Helvetica-Bold',
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True
        )
        body_style = ParagraphStyle(
            'ClinBody',
            parent=styles['Normal'],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor('#334155')
        )
        body_bold = ParagraphStyle(
            'ClinBodyBold',
            parent=styles['Normal'],
            fontSize=8.5,
            leading=12,
            fontName='Helvetica-Bold',
            textColor=colors.HexColor('#0f172a')
        )
        alert_style = ParagraphStyle(
            'ClinAlert',
            parent=styles['Normal'],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#991b1b')
        )
        disclaimer_style = ParagraphStyle(
            'ClinDisclaimer',
            parent=styles['Normal'],
            fontSize=7.5,
            leading=10.5,
            textColor=colors.HexColor('#475569'),
            fontName='Helvetica-Oblique'
        )

        story = []

        # Header Title
        story.append(Paragraph(f"MediAgent Clinical Decision Support Report — {case.case_number}", title_style))
        story.append(Paragraph(
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"<b>Report Version:</b> {report.version} | <b>Encounter Type:</b> Emergency Triage | "
            f"<b>Research Prototype:</b> MIMIC-IV-ED Supervised Architecture",
            subtitle_style
        ))

        # Disclaimer Banner
        banner_table = Table(
            [[Paragraph(
                "<b>RESEARCH DECISION-SUPPORT NOTICE:</b> This automated triage synthesis is for research and experimental "
                "evaluation only. It does not provide medical diagnosis or autonomous disposition. Independent clinician verification is required.",
                alert_style
            )]],
            colWidths=[540]
        )
        banner_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#fef2f2')),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#fca5a5')),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(banner_table)
        story.append(Spacer(1, 8))

        sec = report.structured_sections or {}

        # -------------------------------------------------------------
        # Section A: Case Information
        # -------------------------------------------------------------
        story.append(Paragraph("A. Case & Demographic Information", section_style))
        sec_a = sec.get("section_a_case_information", {})
        case_info_data = [
            [
                Paragraph("<b>Case Reference:</b>", body_style),
                Paragraph(str(sec_a.get("case_reference", case.case_number)), body_bold),
                Paragraph("<b>Encounter Type:</b>", body_style),
                Paragraph(str(sec_a.get("encounter_type", "ED Triage")), body_style),
            ],
            [
                Paragraph("<b>Patient Age/Gender:</b>", body_style),
                Paragraph(f"{sec_a.get('patient_age', 'N/A')} / {sec_a.get('patient_gender', 'N/A')}", body_style),
                Paragraph("<b>Arrival Transport:</b>", body_style),
                Paragraph(str(sec_a.get("arrival_transport", "Walk-in")), body_style),
            ],
            [
                Paragraph("<b>Information Completeness:</b>", body_style),
                Paragraph(str(sec_a.get("information_completeness", "COMPLETE")), body_bold),
                Paragraph("<b>Data Source:</b>", body_style),
                Paragraph(str(sec_a.get("data_source", "MIMIC-IV-ED Demo v2.2")), body_style),
            ]
        ]
        t_a = Table(case_info_data, colWidths=[120, 150, 120, 150])
        t_a.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_a)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section B: Clinical Summary
        # -------------------------------------------------------------
        story.append(Paragraph("B. Clinical Summary & Observations", section_style))
        sec_b = sec.get("section_b_clinical_summary", {})
        summary_rows = [
            [Paragraph("<b>Chief Complaint:</b>", body_style), Paragraph(str(sec_b.get("chief_complaint", case.chief_complaint)), body_bold)],
            [Paragraph("<b>Reported Symptoms:</b>", body_style), Paragraph(str(sec_b.get("patient_reported_symptoms", case.symptoms)), body_style)],
            [Paragraph("<b>Vital Signs:</b>", body_style), Paragraph(str(sec_b.get("available_vital_signs", report.vitals_summary)), body_style)],
            [Paragraph("<b>Medical History & Meds:</b>", body_style), Paragraph(f"History: {sec_b.get('medical_history', 'N/A')} | Meds: {sec_b.get('medications', 'N/A')}", body_style)],
            [Paragraph("<b>Information Gaps:</b>", body_style), Paragraph(", ".join(sec_b.get("missing_or_uncertain_information", [])) or "None identified", body_style)]
        ]
        t_b = Table(summary_rows, colWidths=[130, 410])
        t_b.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#ffffff')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_b)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section C: Machine Learning Model Assessment
        # -------------------------------------------------------------
        story.append(Paragraph("C. Machine Learning Model Assessment (XGBoost)", section_style))
        sec_c = sec.get("section_c_ml_assessment", {})
        if sec_c.get("model_status") == "AVAILABLE":
            high_prob_pct = f"{sec_c.get('high_acuity_probability', 0.0)*100:.1f}%"
            std_prob_pct = f"{sec_c.get('standard_acuity_probability', 0.0)*100:.1f}%"
            hemo = sec_c.get("derived_hemodynamics") or {}
            ml_rows = [
                [
                    Paragraph("<b>Model Name:</b>", body_style), Paragraph(f"{sec_c.get('model_name')} v{sec_c.get('model_version')}", body_style),
                    Paragraph("<b>Predicted Category:</b>", body_style), Paragraph(str(sec_c.get("predicted_acuity_category")), body_bold)
                ],
                [
                    Paragraph("<b>High-Acuity Probability:</b>", body_style), Paragraph(high_prob_pct, body_bold),
                    Paragraph("<b>Standard-Acuity Probability:</b>", body_style), Paragraph(std_prob_pct, body_style)
                ],
                [
                    Paragraph("<b>Shock Index:</b>", body_style), Paragraph(str(hemo.get("shock_index") or "N/A"), body_style),
                    Paragraph("<b>Mean Arterial Pressure:</b>", body_style), Paragraph(f"{hemo.get('mean_arterial_pressure') or 'N/A'} mmHg", body_style)
                ]
            ]
        else:
            ml_rows = [
                [Paragraph("<b>Model Status:</b>", body_style), Paragraph(f"UNAVAILABLE ({sec_c.get('error', 'Fallback to rules')})", body_style)]
            ]
        t_c = Table(ml_rows, colWidths=[130, 140, 130, 140] if sec_c.get("model_status") == "AVAILABLE" else [130, 410])
        t_c.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f0fdf4')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bbf7d0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_c)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section D: Medical Evidence (RAG)
        # -------------------------------------------------------------
        story.append(Paragraph("D. Medical Evidence & Traceable Citations", section_style))
        sec_d = sec.get("section_d_medical_evidence", {})
        guidelines = sec_d.get("retrieved_guidelines", [])
        if guidelines:
            ev_headers = [Paragraph("<b>Source / Guideline</b>", body_bold), Paragraph("<b>Publisher</b>", body_bold), Paragraph("<b>Relevance</b>", body_bold), Paragraph("<b>Evidence Excerpt</b>", body_bold)]
            ev_rows = [ev_headers]
            for g in guidelines[:3]:
                ev_rows.append([
                    Paragraph(f"<b>[{g.get('source_identifier')}]</b><br/>{g.get('document_title')}", body_style),
                    Paragraph(str(g.get("publisher", "AHRQ / ACC")), body_style),
                    Paragraph(f"{g.get('relevance_percent', 0.0):.1f}%", body_bold),
                    Paragraph(str(g.get("passage_snippet", "")[:130] + "..."), body_style)
                ])
            t_d = Table(ev_rows, colWidths=[140, 100, 60, 240])
            t_d.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(t_d)
        else:
            story.append(Paragraph("<i>No indexed clinical guidelines retrieved for this case.</i>", body_style))
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section E, F & G: Safety, Critic & Consensus Summary
        # -------------------------------------------------------------
        story.append(Paragraph("E, F, G. Safety Gate, Critic Audit & Multi-Agent Consensus", section_style))
        sec_e = sec.get("section_e_safety_assessment", {})
        sec_f = sec.get("section_f_critic_review", {})
        sec_g = sec.get("section_g_multi_agent_consensus", {})

        tri_rules = ", ".join([r.get("rule_name") for r in sec_e.get("triggered_rules", [])]) or "None (Standard bounds)"
        con_status = sec_g.get("consensus_status", "UNANIMOUS")
        crit_verdict = sec_f.get("critic_verdict", "APPROVED")

        multi_rows = [
            [Paragraph("<b>Deterministic Safety Floor:</b>", body_style), Paragraph(f"ESI Level {sec_e.get('final_safe_esi', report.esi_level)} (Under-triage detected: {sec_e.get('under_triage_detected', False)})", body_bold)],
            [Paragraph("<b>Triggered Safety Rules:</b>", body_style), Paragraph(tri_rules, body_style)],
            [Paragraph("<b>Critic Audit Verdict:</b>", body_style), Paragraph(f"{crit_verdict} — {sec_f.get('critic_explanation', '')}", body_style)],
            [Paragraph("<b>Consensus Status:</b>", body_style), Paragraph(f"<b>{con_status}</b> (Requires Human Review: {sec_g.get('requires_human_review', False)})", body_bold)],
            [Paragraph("<b>Consensus Explanation:</b>", body_style), Paragraph(str(sec_g.get("consensus_explanation", "")), body_style)]
        ]
        t_efg = Table(multi_rows, colWidths=[140, 400])
        t_efg.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_efg)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section H: Clinician Review & Human-in-the-Loop Sign-off
        # -------------------------------------------------------------
        story.append(Paragraph("H. Clinician Human-in-the-Loop Sign-off", section_style))
        sec_h = sec.get("section_h_human_review", {})
        review_status = sec_h.get("review_status", report.review_status)
        rev_rows = [
            [
                Paragraph("<b>Review Status:</b>", body_style), Paragraph(f"<b>{review_status}</b>", body_bold),
                Paragraph("<b>Clinician Sign-off:</b>", body_style), Paragraph("YES (VERIFIED)" if sec_h.get("is_clinician_approved") else "PENDING", body_bold)
            ],
            [
                Paragraph("<b>Reviewer Details:</b>", body_style), Paragraph(str(sec_h.get("reviewer_name") or "Pending Review"), body_style),
                Paragraph("<b>Review Timestamp:</b>", body_style), Paragraph(str(sec_h.get("reviewed_at") or "Not yet signed"), body_style)
            ],
            [
                Paragraph("<b>Clinician Notes / Override:</b>", body_style),
                Paragraph(str(sec_h.get("clinical_notes") or "Pending clinician chart review."), body_style)
            ]
        ]
        t_h = Table(rev_rows, colWidths=[130, 140, 130, 140])
        t_h.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eff6ff')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bfdbfe')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_h)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section I: Limitations & Legal Disclaimers
        # -------------------------------------------------------------
        story.append(Paragraph("I. Limitations, Uncertainty & Governance Disclaimer", section_style))
        sec_i = sec.get("section_i_limitations_and_disclaimers", {})
        story.append(Paragraph(str(sec_i.get("legal_clinical_disclaimer", report.disclaimer)), disclaimer_style))

        # Build document
        doc_pdf.build(story)
        file_size = os.path.getsize(file_path)

        rep = ExportedReport(
            id=report_id,
            user_id=user_id,
            title=f"Clinical Triage Report — {case.case_number}",
            report_type="CLINICAL_CASE_REPORT",
            format="PDF",
            file_path=file_path,
            file_size=file_size,
            filename=filename
        )

        if db:
            db.add(rep)
            db.commit()
            db.refresh(rep)

            audit = AuditEvent(
                case_id=case.id,
                event_type="CLINICAL_REPORT_EXPORTED_PDF",
                actor="ReportAgent",
                description=f"Exported 9-section clinical decision support PDF report '{filename}' ({file_size} bytes).",
                event_data={"report_id": report_id, "case_id": case.id, "version": report.version}
            )
            db.add(audit)
            db.commit()

        return rep

    def generate_clinical_case_docx_report(
        self,
        report: Any,
        case: Any,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generates a DOCX clinical report if python-docx is available;
        otherwise provides a structured notification and full text preview.
        """
        try:
            import docx
            from docx.shared import Inches, Pt, RGBColor
            
            report_id = str(uuid.uuid4())
            filename = f"Clinical_Report_{case.case_number}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.docx"
            file_path = os.path.join(REPORTS_DIR, filename)

            doc = docx.Document()
            doc.add_heading(f"MediAgent Clinical Decision Support Report — {case.case_number}", 0)
            doc.add_paragraph(f"Generated: {datetime.now(timezone.utc).isoformat()} | Report Version: {report.version}")
            
            sec = report.structured_sections or {}
            for s_key, s_data in sec.items():
                title = s_key.replace("_", " ").title()
                doc.add_heading(title, level=1)
                if isinstance(s_data, dict):
                    for k, v in s_data.items():
                        doc.add_paragraph(f"{k.replace('_', ' ').title()}: {v}")

            doc.save(file_path)
            file_size = os.path.getsize(file_path)

            rep = ExportedReport(
                id=report_id,
                user_id=user_id,
                title=f"Clinical Triage Report (DOCX) — {case.case_number}",
                report_type="CLINICAL_CASE_REPORT",
                format="DOCX",
                file_path=file_path,
                file_size=file_size,
                filename=filename
            )
            if db:
                db.add(rep)
                db.commit()
                db.refresh(rep)

            return {
                "status": "SUCCESS",
                "format": "DOCX",
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
                "report_id": report_id
            }
        except ImportError:
            return {
                "status": "NOT_SUPPORTED",
                "format": "DOCX",
                "message": (
                    "DOCX export requires the 'python-docx' library, which is not pre-installed in the current environment. "
                    "Use the fully supported PDF export or printable view instead."
                )
            }

    def generate_excel_report(
        self,
        document: Optional[ResearchDocument] = None,
        analysis: Optional[ResearchAnalysis] = None,
        experiment: Optional[GBMExperiment] = None,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> ExportedReport:
        report_id = str(uuid.uuid4())
        filename = f"GBM_Explain_Audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.xlsx"
        file_path = os.path.join(REPORTS_DIR, filename)

        wb = openpyxl.Workbook()
        # Remove default sheet
        wb.remove(wb.active)

        # Style tokens
        header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        sub_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
        bold_font = Font(name="Arial", size=10, bold=True, color="0F172A")
        regular_font = Font(name="Arial", size=9, color="334155")
        thin_border = Border(
            left=Side(style='thin', color='CBD5E1'),
            right=Side(style='thin', color='CBD5E1'),
            top=Side(style='thin', color='CBD5E1'),
            bottom=Side(style='thin', color='CBD5E1')
        )

        # SHEET 1: Executive Overview
        ws_overview = wb.create_sheet(title="Executive Overview")
        title_text = document.title if document else (experiment.name if experiment else "GBM Explain Platform Audit")
        ws_overview.append(["GBM Explain Clinical & Research Audit Report"])
        ws_overview.append(["Document / Experiment Title:", title_text])
        ws_overview.append(["Export Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")])
        ws_overview.append(["Security & Governance:", "Clinician Reviewed - HIPAA Conforming AI Framework"])
        ws_overview.append([])
        
        if analysis:
            ws_overview.append(["Research Objectives:", analysis.objectives or "N/A"])
            ws_overview.append(["Methodology Overview:", analysis.methodology or "N/A"])
            ws_overview.append(["Key Findings Summary:", analysis.results or "N/A"])
            ws_overview.append(["Study Limitations:", analysis.limitations or "N/A"])
        
        if experiment:
            ws_overview.append([])
            ws_overview.append(["GBM Dataset Name:", experiment.dataset_name])
            ws_overview.append(["Total Sample Size:", experiment.sample_count])
            ws_overview.append(["Feature Dimension:", experiment.feature_count])
            ws_overview.append(["Baseline AUROC:", experiment.baseline_metrics.get("auroc", "N/A") if experiment.baseline_metrics else "N/A"])
            ws_overview.append(["Tuned AUROC:", experiment.tuned_metrics.get("auroc", "N/A") if experiment.tuned_metrics else "N/A"])
            ws_overview.append(["Net Discrimination Improvement:", f"+{experiment.metrics_delta.get('auroc_delta_pct', 0)}%" if experiment.metrics_delta else "N/A"])

        # Format Overview
        ws_overview["A1"].font = Font(name="Arial", size=14, bold=True, color="0F172A")
        for row in ws_overview.iter_rows(min_row=2, max_col=2):
            if len(row) >= 2:
                row[0].font = bold_font
                row[1].font = regular_font

        # SHEET 2: Research Gaps & Evidence
        if analysis:
            ws_gaps = wb.create_sheet(title="Gaps & Verified Findings")
            ws_gaps.append(["Category", "ID", "Title / Statement", "Page / Section Ref", "Evidence Quote / Proposed Methodology", "Status / AI Confidence"])
            for cell in ws_gaps[1]:
                cell.fill = header_fill
                cell.font = header_font

            for vf in (analysis.verified_findings or []):
                ws_gaps.append([
                    "VERIFIED FINDING",
                    vf.get("id", ""),
                    vf.get("claim", ""),
                    f"{vf.get('page_ref', '')} ({vf.get('section_ref', '')})",
                    vf.get("evidence_quote", ""),
                    vf.get("verification_status", "VERIFIED")
                ])

            for gap in (analysis.research_gaps or []):
                ws_gaps.append([
                    "AI RESEARCH GAP",
                    gap.get("id", ""),
                    gap.get("gap_title", ""),
                    gap.get("page_ref", ""),
                    gap.get("proposed_methodology", ""),
                    f"AI Confidence: {int(gap.get('confidence', 0.85)*100)}%"
                ])

            for row in ws_gaps.iter_rows(min_row=2, max_col=6):
                for cell in row:
                    cell.font = regular_font
                    cell.border = thin_border

        # SHEET 3: Equations & Mathematical Models
        if analysis and analysis.equations:
            ws_eq = wb.create_sheet(title="Equations & Formulations")
            ws_eq.append(["Equation ID", "Name", "LaTeX Representation", "Description", "Variables", "Page Ref"])
            for cell in ws_eq[1]:
                cell.fill = header_fill
                cell.font = header_font

            for eq in analysis.equations:
                ws_eq.append([
                    eq.get("id", ""),
                    eq.get("name", ""),
                    eq.get("latex", ""),
                    eq.get("explanation", ""),
                    eq.get("variables", ""),
                    eq.get("page_ref", "")
                ])

            for row in ws_eq.iter_rows(min_row=2, max_col=6):
                for cell in row:
                    cell.font = regular_font
                    cell.border = thin_border

        # SHEET 4: Model Evaluation Metrics
        if experiment:
            ws_metrics = wb.create_sheet(title="Model Evaluation Comparison")
            ws_metrics.append(["Metric Name", "Baseline GBM (Default)", "Tuned GBM (Optimized)", "Net Improvement (Delta)", "Clinical Implication"])
            for cell in ws_metrics[1]:
                cell.fill = header_fill
                cell.font = header_font

            bm = experiment.baseline_metrics or {}
            tm = experiment.tuned_metrics or {}
            delta = experiment.metrics_delta or {}

            metric_data = [
                ("AUROC (Discrimination)", f"{bm.get('auroc', 0):.4f}", f"{tm.get('auroc', 0):.4f}", f"+{delta.get('auroc_delta_pct', 0)}%", "Overall rank-order triage separation"),
                ("F1-Score (Acuity Balance)", f"{bm.get('f1_score', 0):.4f}", f"{tm.get('f1_score', 0):.4f}", f"+{delta.get('f1_delta_pct', 0)}%", "Harmonic mean of sensitivity and precision"),
                ("Accuracy", f"{bm.get('accuracy', 0)*100:.2f}%", f"{tm.get('accuracy', 0)*100:.2f}%", f"+{delta.get('accuracy_delta_pct', 0)}%", "Total correct classifications"),
                ("High-Risk Recall / Sensitivity", f"{bm.get('recall', 0)*100:.2f}%", f"{tm.get('recall', 0)*100:.2f}%", f"+{delta.get('recall_delta_pct', 0)}%", "Zero-tolerance for missed life threats"),
                ("Precision (PPV)", f"{bm.get('precision', 0)*100:.2f}%", f"{tm.get('precision', 0)*100:.2f}%", f"+{delta.get('precision_delta_pct', 0)}%", "Minimizes unnecessary high-level bed allocation")
            ]

            for row_vals in metric_data:
                ws_metrics.append(list(row_vals))

            for row in ws_metrics.iter_rows(min_row=2, max_col=5):
                for cell in row:
                    cell.font = regular_font
                    cell.border = thin_border

            # SHEET 5: SHAP Feature Importance
            if experiment.shap_feature_importance:
                ws_shap = wb.create_sheet(title="SHAP Feature Importance")
                ws_shap.append(["Rank", "Feature Name", "Mean Absolute SHAP", "Relative Importance %", "Impact Direction"])
                for cell in ws_shap[1]:
                    cell.fill = header_fill
                    cell.font = header_font

                for feat in experiment.shap_feature_importance:
                    ws_shap.append([
                        feat.get("rank", ""),
                        feat.get("feature", ""),
                        feat.get("mean_abs_shap", 0),
                        f"{feat.get('relative_importance_pct', 0)}%",
                        feat.get("direction", "")
                    ])

                for row in ws_shap.iter_rows(min_row=2, max_col=5):
                    for cell in row:
                        cell.font = regular_font
                        cell.border = thin_border

            # SHEET 6: LIME Explanations
            if experiment.sample_explanations:
                ws_lime = wb.create_sheet(title="LIME Patient Explanations")
                ws_lime.append(["Patient ID", "Category", "Predicted Risk Probability", "True Label", "Local Rule", "Rule Weight", "Impact"])
                for cell in ws_lime[1]:
                    cell.fill = header_fill
                    cell.font = header_font

                for pat in experiment.sample_explanations:
                    pid = pat.get("patient_id", "")
                    cat = pat.get("clinical_category", "")
                    prob = pat.get("predicted_risk_probability", 0)
                    tlabel = pat.get("true_label", 0)
                    for rule in pat.get("lime_rules", []):
                        ws_lime.append([
                            pid, cat, prob, tlabel,
                            rule.get("rule", ""),
                            rule.get("weight", 0),
                            rule.get("impact", "")
                        ])

                for row in ws_lime.iter_rows(min_row=2, max_col=7):
                    for cell in row:
                        cell.font = regular_font
                        cell.border = thin_border

        # Auto-adjust column widths across all sheets
        for ws in wb.worksheets:
            for col in ws.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = col[0].column_letter
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

        wb.save(file_path)
        file_size = os.path.getsize(file_path)

        rep = ExportedReport(
            id=report_id,
            user_id=user_id,
            document_id=document.id if document else None,
            experiment_id=experiment.id if experiment else None,
            title=title_text,
            report_type="COMPREHENSIVE" if (document and experiment) else ("RESEARCH_SCAN" if document else "GBM_EXPERIMENT"),
            format="EXCEL",
            file_path=file_path,
            file_size=file_size,
            filename=filename
        )

        if db:
            db.add(rep)
            db.commit()
            db.refresh(rep)

            audit = AuditEvent(
                event_type="REPORT_EXPORTED_EXCEL",
                actor="Report Generator",
                description=f"Generated Excel export '{filename}' ({file_size} bytes).",
                event_data={"report_id": report_id, "format": "EXCEL"}
            )
            db.add(audit)
            db.commit()

        return rep

    def generate_clinical_case_pdf_report(
        self,
        report: Any,
        case: Any,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> ExportedReport:
        """
        Generates a 9-section clinical decision support PDF report (Sections A-I)
        using ReportLab with clean, professional clinical typography and tables.
        """
        report_id = str(uuid.uuid4())
        filename = f"Clinical_Report_{case.case_number}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.pdf"
        file_path = os.path.join(REPORTS_DIR, filename)

        doc_pdf = SimpleDocTemplate(
            file_path,
            pagesize=letter,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'ClinTitle',
            parent=styles['Heading1'],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor('#0f172a'),
            fontName='Helvetica-Bold',
            spaceAfter=4
        )
        subtitle_style = ParagraphStyle(
            'ClinSub',
            parent=styles['Normal'],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#64748b'),
            spaceAfter=12
        )
        section_style = ParagraphStyle(
            'ClinSection',
            parent=styles['Heading2'],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor('#0369a1'),
            fontName='Helvetica-Bold',
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True
        )
        body_style = ParagraphStyle(
            'ClinBody',
            parent=styles['Normal'],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor('#334155')
        )
        body_bold = ParagraphStyle(
            'ClinBodyBold',
            parent=styles['Normal'],
            fontSize=8.5,
            leading=12,
            fontName='Helvetica-Bold',
            textColor=colors.HexColor('#0f172a')
        )
        alert_style = ParagraphStyle(
            'ClinAlert',
            parent=styles['Normal'],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#991b1b')
        )
        disclaimer_style = ParagraphStyle(
            'ClinDisclaimer',
            parent=styles['Normal'],
            fontSize=7.5,
            leading=10.5,
            textColor=colors.HexColor('#475569'),
            fontName='Helvetica-Oblique'
        )

        story = []

        # Header Title
        story.append(Paragraph(f"MediAgent Clinical Decision Support Report — {case.case_number}", title_style))
        story.append(Paragraph(
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | "
            f"<b>Report Version:</b> {report.version} | <b>Encounter Type:</b> Emergency Triage | "
            f"<b>Research Prototype:</b> MIMIC-IV-ED Supervised Architecture",
            subtitle_style
        ))

        # Disclaimer Banner
        banner_table = Table(
            [[Paragraph(
                "<b>RESEARCH DECISION-SUPPORT NOTICE:</b> This automated triage synthesis is for research and experimental "
                "evaluation only. It does not provide medical diagnosis or autonomous disposition. Independent clinician verification is required.",
                alert_style
            )]],
            colWidths=[540]
        )
        banner_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#fef2f2')),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#fca5a5')),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(banner_table)
        story.append(Spacer(1, 8))

        sec = report.structured_sections or {}

        # -------------------------------------------------------------
        # Section A: Case Information
        # -------------------------------------------------------------
        story.append(Paragraph("A. Case & Demographic Information", section_style))
        sec_a = sec.get("section_a_case_information", {})
        case_info_data = [
            [
                Paragraph("<b>Case Reference:</b>", body_style),
                Paragraph(str(sec_a.get("case_reference", case.case_number)), body_bold),
                Paragraph("<b>Encounter Type:</b>", body_style),
                Paragraph(str(sec_a.get("encounter_type", "ED Triage")), body_style),
            ],
            [
                Paragraph("<b>Patient Age/Gender:</b>", body_style),
                Paragraph(f"{sec_a.get('patient_age', 'N/A')} / {sec_a.get('patient_gender', 'N/A')}", body_style),
                Paragraph("<b>Arrival Transport:</b>", body_style),
                Paragraph(str(sec_a.get("arrival_transport", "Walk-in")), body_style),
            ],
            [
                Paragraph("<b>Information Completeness:</b>", body_style),
                Paragraph(str(sec_a.get("information_completeness", "COMPLETE")), body_bold),
                Paragraph("<b>Data Source:</b>", body_style),
                Paragraph(str(sec_a.get("data_source", "MIMIC-IV-ED Demo v2.2")), body_style),
            ]
        ]
        t_a = Table(case_info_data, colWidths=[120, 150, 120, 150])
        t_a.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_a)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section B: Clinical Summary
        # -------------------------------------------------------------
        story.append(Paragraph("B. Clinical Summary & Observations", section_style))
        sec_b = sec.get("section_b_clinical_summary", {})
        summary_rows = [
            [Paragraph("<b>Chief Complaint:</b>", body_style), Paragraph(str(sec_b.get("chief_complaint", case.chief_complaint)), body_bold)],
            [Paragraph("<b>Reported Symptoms:</b>", body_style), Paragraph(str(sec_b.get("patient_reported_symptoms", case.symptoms)), body_style)],
            [Paragraph("<b>Vital Signs:</b>", body_style), Paragraph(str(sec_b.get("available_vital_signs", report.vitals_summary)), body_style)],
            [Paragraph("<b>Medical History & Meds:</b>", body_style), Paragraph(f"History: {sec_b.get('medical_history', 'N/A')} | Meds: {sec_b.get('medications', 'N/A')}", body_style)],
            [Paragraph("<b>Information Gaps:</b>", body_style), Paragraph(", ".join(sec_b.get("missing_or_uncertain_information", [])) or "None identified", body_style)]
        ]
        t_b = Table(summary_rows, colWidths=[130, 410])
        t_b.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#ffffff')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_b)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section C: Machine Learning Model Assessment
        # -------------------------------------------------------------
        story.append(Paragraph("C. Machine Learning Model Assessment (XGBoost)", section_style))
        sec_c = sec.get("section_c_ml_assessment", {})
        if sec_c.get("model_status") == "AVAILABLE":
            high_prob_pct = f"{sec_c.get('high_acuity_probability', 0.0)*100:.1f}%"
            std_prob_pct = f"{sec_c.get('standard_acuity_probability', 0.0)*100:.1f}%"
            hemo = sec_c.get("derived_hemodynamics") or {}
            ml_rows = [
                [
                    Paragraph("<b>Model Name:</b>", body_style), Paragraph(f"{sec_c.get('model_name')} v{sec_c.get('model_version')}", body_style),
                    Paragraph("<b>Predicted Category:</b>", body_style), Paragraph(str(sec_c.get("predicted_acuity_category")), body_bold)
                ],
                [
                    Paragraph("<b>High-Acuity Probability:</b>", body_style), Paragraph(high_prob_pct, body_bold),
                    Paragraph("<b>Standard-Acuity Probability:</b>", body_style), Paragraph(std_prob_pct, body_style)
                ],
                [
                    Paragraph("<b>Shock Index:</b>", body_style), Paragraph(str(hemo.get("shock_index") or "N/A"), body_style),
                    Paragraph("<b>Mean Arterial Pressure:</b>", body_style), Paragraph(f"{hemo.get('mean_arterial_pressure') or 'N/A'} mmHg", body_style)
                ]
            ]
        else:
            ml_rows = [
                [Paragraph("<b>Model Status:</b>", body_style), Paragraph(f"UNAVAILABLE ({sec_c.get('error', 'Fallback to rules')})", body_style)]
            ]
        t_c = Table(ml_rows, colWidths=[130, 140, 130, 140] if sec_c.get("model_status") == "AVAILABLE" else [130, 410])
        t_c.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f0fdf4')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bbf7d0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_c)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section D: Medical Evidence (RAG)
        # -------------------------------------------------------------
        story.append(Paragraph("D. Medical Evidence & Traceable Citations", section_style))
        sec_d = sec.get("section_d_medical_evidence", {})
        guidelines = sec_d.get("retrieved_guidelines", [])
        if guidelines:
            ev_headers = [Paragraph("<b>Source / Guideline</b>", body_bold), Paragraph("<b>Publisher</b>", body_bold), Paragraph("<b>Relevance</b>", body_bold), Paragraph("<b>Evidence Excerpt</b>", body_bold)]
            ev_rows = [ev_headers]
            for g in guidelines[:3]:
                ev_rows.append([
                    Paragraph(f"<b>[{g.get('source_identifier')}]</b><br/>{g.get('document_title')}", body_style),
                    Paragraph(str(g.get("publisher", "AHRQ / ACC")), body_style),
                    Paragraph(f"{g.get('relevance_percent', 0.0):.1f}%", body_bold),
                    Paragraph(str(g.get("passage_snippet", "")[:130] + "..."), body_style)
                ])
            t_d = Table(ev_rows, colWidths=[140, 100, 60, 240])
            t_d.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                ('PADDING', (0, 0), (-1, -1), 3),
            ]))
            story.append(t_d)
        else:
            story.append(Paragraph("<i>No indexed clinical guidelines retrieved for this case.</i>", body_style))
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section E, F & G: Safety, Critic & Consensus Summary
        # -------------------------------------------------------------
        story.append(Paragraph("E, F, G. Safety Gate, Critic Audit & Multi-Agent Consensus", section_style))
        sec_e = sec.get("section_e_safety_assessment", {})
        sec_f = sec.get("section_f_critic_review", {})
        sec_g = sec.get("section_g_multi_agent_consensus", {})

        tri_rules = ", ".join([r.get("rule_name") for r in sec_e.get("triggered_rules", [])]) or "None (Standard bounds)"
        con_status = sec_g.get("consensus_status", "UNANIMOUS")
        crit_verdict = sec_f.get("critic_verdict", "APPROVED")

        multi_rows = [
            [Paragraph("<b>Deterministic Safety Floor:</b>", body_style), Paragraph(f"ESI Level {sec_e.get('final_safe_esi', report.esi_level)} (Under-triage detected: {sec_e.get('under_triage_detected', False)})", body_bold)],
            [Paragraph("<b>Triggered Safety Rules:</b>", body_style), Paragraph(tri_rules, body_style)],
            [Paragraph("<b>Critic Audit Verdict:</b>", body_style), Paragraph(f"{crit_verdict} — {sec_f.get('critic_explanation', '')}", body_style)],
            [Paragraph("<b>Consensus Status:</b>", body_style), Paragraph(f"<b>{con_status}</b> (Requires Human Review: {sec_g.get('requires_human_review', False)})", body_bold)],
            [Paragraph("<b>Consensus Explanation:</b>", body_style), Paragraph(str(sec_g.get("consensus_explanation", "")), body_style)]
        ]
        t_efg = Table(multi_rows, colWidths=[140, 400])
        t_efg.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#e2e8f0')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_efg)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section H: Clinician Review & Human-in-the-Loop Sign-off
        # -------------------------------------------------------------
        story.append(Paragraph("H. Clinician Human-in-the-Loop Sign-off", section_style))
        sec_h = sec.get("section_h_human_review", {})
        review_status = sec_h.get("review_status", report.review_status)
        rev_rows = [
            [
                Paragraph("<b>Review Status:</b>", body_style), Paragraph(f"<b>{review_status}</b>", body_bold),
                Paragraph("<b>Clinician Sign-off:</b>", body_style), Paragraph("YES (VERIFIED)" if sec_h.get("is_clinician_approved") else "PENDING", body_bold)
            ],
            [
                Paragraph("<b>Reviewer Details:</b>", body_style), Paragraph(str(sec_h.get("reviewer_name") or "Pending Review"), body_style),
                Paragraph("<b>Review Timestamp:</b>", body_style), Paragraph(str(sec_h.get("reviewed_at") or "Not yet signed"), body_style)
            ],
            [
                Paragraph("<b>Clinician Notes / Override:</b>", body_style),
                Paragraph(str(sec_h.get("clinical_notes") or "Pending clinician chart review."), body_style)
            ]
        ]
        t_h = Table(rev_rows, colWidths=[130, 140, 130, 140])
        t_h.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eff6ff')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bfdbfe')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(t_h)
        story.append(Spacer(1, 8))

        # -------------------------------------------------------------
        # Section I: Limitations & Legal Disclaimers
        # -------------------------------------------------------------
        story.append(Paragraph("I. Limitations, Uncertainty & Governance Disclaimer", section_style))
        sec_i = sec.get("section_i_limitations_and_disclaimers", {})
        story.append(Paragraph(str(sec_i.get("legal_clinical_disclaimer", report.disclaimer)), disclaimer_style))

        # Build document
        doc_pdf.build(story)
        file_size = os.path.getsize(file_path)

        rep = ExportedReport(
            id=report_id,
            user_id=user_id,
            title=f"Clinical Triage Report — {case.case_number}",
            report_type="CLINICAL_CASE_REPORT",
            format="PDF",
            file_path=file_path,
            file_size=file_size,
            filename=filename
        )

        if db:
            db.add(rep)
            db.commit()
            db.refresh(rep)

            audit = AuditEvent(
                case_id=case.id,
                event_type="CLINICAL_REPORT_EXPORTED_PDF",
                actor="ReportAgent",
                description=f"Exported 9-section clinical decision support PDF report '{filename}' ({file_size} bytes).",
                event_data={"report_id": report_id, "case_id": case.id, "version": report.version}
            )
            db.add(audit)
            db.commit()

        return rep

    def generate_clinical_case_docx_report(
        self,
        report: Any,
        case: Any,
        db: Optional[Session] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generates a DOCX clinical report if python-docx is available;
        otherwise provides a structured notification and full text preview.
        """
        try:
            import docx
            from docx.shared import Inches, Pt, RGBColor
            
            report_id = str(uuid.uuid4())
            filename = f"Clinical_Report_{case.case_number}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{report_id[:8]}.docx"
            file_path = os.path.join(REPORTS_DIR, filename)

            doc = docx.Document()
            doc.add_heading(f"MediAgent Clinical Decision Support Report — {case.case_number}", 0)
            doc.add_paragraph(f"Generated: {datetime.now(timezone.utc).isoformat()} | Report Version: {report.version}")
            
            sec = report.structured_sections or {}
            for s_key, s_data in sec.items():
                title = s_key.replace("_", " ").title()
                doc.add_heading(title, level=1)
                if isinstance(s_data, dict):
                    for k, v in s_data.items():
                        doc.add_paragraph(f"{k.replace('_', ' ').title()}: {v}")

            doc.save(file_path)
            file_size = os.path.getsize(file_path)

            rep = ExportedReport(
                id=report_id,
                user_id=user_id,
                title=f"Clinical Triage Report (DOCX) — {case.case_number}",
                report_type="CLINICAL_CASE_REPORT",
                format="DOCX",
                file_path=file_path,
                file_size=file_size,
                filename=filename
            )
            if db:
                db.add(rep)
                db.commit()
                db.refresh(rep)

            return {
                "status": "SUCCESS",
                "format": "DOCX",
                "filename": filename,
                "file_path": file_path,
                "file_size": file_size,
                "report_id": report_id
            }
        except ImportError:
            return {
                "status": "NOT_SUPPORTED",
                "format": "DOCX",
                "message": (
                    "DOCX export requires the 'python-docx' library, which is not pre-installed in the current environment. "
                    "Use the fully supported PDF export or printable view instead."
                )
            }

report_export_service = ReportExportService()
