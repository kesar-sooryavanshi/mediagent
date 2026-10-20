import re
import math
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.core.database import SessionLocal
from app.models.domain import EvidenceChunk

DEFAULT_MEDICAL_CORPUS = [
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 2: ESI Conceptual Model",
        "source_identifier": "ESI_HANDBOOK_V4_CH2",
        "section": "Decision Algorithm Overview",
        "publication_date": "2012-05-01",
        "content": (
            "The Emergency Severity Index (ESI) is a five-level emergency department triage algorithm. "
            "ESI Level 1 requires immediate life-saving intervention (e.g. cardiac arrest, severe respiratory distress, unresponsiveness). "
            "ESI Level 2 represents high-risk situations, confusion/lethargy/disorientation, or severe pain/distress (e.g. chest pain suspected acute coronary syndrome, severe asthma exacerbation, ectopic pregnancy, acute stroke signs). "
            "Patients assigned ESI Level 2 should not wait for physician evaluation and require rapid bedside nursing assessment."
        )
    },
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 3: High-Risk Presentations",
        "source_identifier": "ESI_HANDBOOK_V4_CH3",
        "section": "Red Flag Criteria & High-Risk Triage",
        "publication_date": "2012-05-01",
        "content": (
            "High-risk situations are those where a delay in treatment could result in severe morbidity or mortality. "
            "Examples include active chest pain with diaphoresis, sudden onset severe headache ('thunderclap'), syncope or presyncope with palpitations, signs of stroke (FAST positive), severe dyspnea with SpO2 < 92%, or high fever in immunocompromised/infant patients. "
            "Vital sign criteria for ESI 2 in adult patients: Heart Rate > 100 bpm or < 50 bpm, Respiratory Rate > 20 or < 10 breaths/min, SpO2 < 92% on room air."
        )
    },
    {
        "document_title": "2021 AHA/ACC Guideline for the Evaluation and Diagnosis of Chest Pain",
        "source_identifier": "AHA_ACC_CHEST_PAIN_2021",
        "section": "Emergency Triage of Chest Pain",
        "publication_date": "2021-11-01",
        "content": (
            "Patients presenting with acute chest pain, pressure, tightness, or discomfort radiating to the left arm, neck, or jaw must be triaged immediately as high-acuity (ESI Level 2 or 1 if hemodynamic instability is present). "
            "An electrocardiogram (ECG) should be acquired and interpreted within 10 minutes of arrival. "
            "A normal vital sign presentation does NOT rule out Acute Coronary Syndrome (ACS); clinical history and symptom progression drive immediate escalation."
        )
    },
    {
        "document_title": "Surviving Sepsis Campaign International Guidelines 2021",
        "source_identifier": "SEPSIS_CAMPAIGN_2021",
        "section": "Screening and Early Identification",
        "publication_date": "2021-10-01",
        "content": (
            "Sepsis is a life-threatening organ dysfunction caused by a dysregulated host response to infection. "
            "Red-flag indicators include temperature > 38.3°C or < 36.0°C combined with tachycardia (HR > 90 bpm), tachypnea (RR > 20 bpm), altered mental status, or hypotension (Systolic BP < 90 mmHg). "
            "Patients meeting systemic inflammatory response criteria with suspected infection should be triaged as ESI Level 2 for urgent blood cultures and empiric antimicrobial therapy."
        )
    },
    {
        "document_title": "Global Initiative for Asthma (GINA) Report 2023",
        "source_identifier": "GINA_ASTHMA_2023",
        "section": "Acute Asthma Exacerbation Triage",
        "publication_date": "2023-05-01",
        "content": (
            "Severe asthma exacerbation warning signs: inability to speak in complete sentences, accessory muscle use, silent chest, tachypnea > 25/min, tachycardia > 110/min, or oxygen saturation < 92%. "
            "Silent chest or exhaustion indicates impending respiratory failure requiring immediate Level 1 resuscitation. Moderate distress warrants Level 2 triage."
        )
    },
    {
        "document_title": "ESI Implementation Handbook Version 4 - Chapter 4: Resource Prediction",
        "source_identifier": "ESI_HANDBOOK_V4_CH4",
        "section": "Resource Count for ESI Levels 3, 4, 5",
        "publication_date": "2012-05-01",
        "content": (
            "For patients who do not meet Level 1 or Level 2 criteria, triage classification is based on predicted resource needs. "
            "ESI Level 3: Needs 2 or more resources (e.g. X-ray + Blood test + IV fluids). Vital signs must be within safe ranges. "
            "ESI Level 4: Needs 1 resource (e.g. simple X-ray or suture/dressing). "
            "ESI Level 5: Needs 0 resources (e.g. prescription refill, simple wound re-check)."
        )
    }
]

class MedicalVectorStore:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.chunks: List[Dict[str, Any]] = []
        self.is_indexed = False

    def seed_initial_corpus(self, db_session):
        existing_count = db_session.query(EvidenceChunk).count()
        if existing_count == 0:
            for item in DEFAULT_MEDICAL_CORPUS:
                chunk = EvidenceChunk(
                    document_title=item["document_title"],
                    source_identifier=item["source_identifier"],
                    section=item.get("section", ""),
                    content=item["content"],
                    publication_date=item.get("publication_date", "2023-01-01"),
                    chunk_metadata={"tags": ["triage", "esi", "clinical-guideline"]}
                )
                db_session.add(chunk)
            db_session.commit()

    def build_index(self, db_session):
        self.seed_initial_corpus(db_session)
        db_chunks = db_session.query(EvidenceChunk).all()
        self.chunks = []
        texts = []
        for c in db_chunks:
            chunk_dict = {
                "id": c.id,
                "document_title": c.document_title,
                "source_identifier": c.source_identifier,
                "section": c.section,
                "content": c.content,
                "publication_date": c.publication_date
            }
            self.chunks.append(chunk_dict)
            texts.append(f"{c.document_title} {c.section} {c.content}")
        
        if texts:
            self.vectorizer.fit(texts)
            self.tfidf_matrix = self.vectorizer.transform(texts)
            self.is_indexed = True

    def search(self, query: str, top_k: int = 4, db_session=None) -> List[Dict[str, Any]]:
        if not self.is_indexed and db_session is not None:
            self.build_index(db_session)
        
        if not self.is_indexed or not self.chunks:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        
        # Sort indices by similarity score descending
        sorted_indices = similarities.argsort()[::-1]
        
        results = []
        for idx in sorted_indices[:top_k]:
            score = float(similarities[idx])
            chunk = self.chunks[idx].copy()
            chunk["score"] = round(score, 4)
            results.append(chunk)
            
        return results

vector_store = MedicalVectorStore()
