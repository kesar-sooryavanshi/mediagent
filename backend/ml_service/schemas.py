"""
Pydantic Schemas for MediAgent Standalone ML Triage Prediction Service
Location: backend/ml_service/schemas.py
"""

from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel, Field, ConfigDict, field_validator


class HealthResponse(BaseModel):
    status: str = Field(..., description="Service health status ('healthy' or 'degraded')")
    model_loaded: bool = Field(..., description="Whether the trained model artifact is loaded")
    model_name: str = Field(..., description="Name of the active model")
    timestamp_utc: str = Field(..., description="UTC timestamp of the health check")


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    training_date_utc: str
    dataset: str
    target_definition: Dict[str, str]
    expected_feature_count: int
    exact_feature_order: List[str]
    imputation_training_medians: Dict[str, float]
    clinical_safety_notice: str
    research_only_disclaimer: str


class TriagePredictionRequest(BaseModel):
    """
    Triage-station patient presentation features.
    Disallows unexpected/extra fields to prevent data leakage and schema corruption.
    """
    model_config = ConfigDict(extra="forbid")

    # Vital Signs
    temperature: Optional[float] = Field(
        None, ge=30.0, le=115.0,
        description="Body temperature (Fahrenheit; entries < 50.0 automatically converted from Celsius)"
    )
    heartrate: Optional[float] = Field(
        None, ge=20.0, le=280.0,
        description="Heart rate (beats per minute)"
    )
    resprate: Optional[float] = Field(
        None, ge=4.0, le=70.0,
        description="Respiratory rate (breaths per minute)"
    )
    o2sat: Optional[float] = Field(
        None, ge=40.0, le=100.0,
        description="Oxygen saturation percentage (0-100%)"
    )
    sbp: Optional[float] = Field(
        None, ge=40.0, le=300.0,
        description="Systolic blood pressure (mmHg)"
    )
    dbp: Optional[float] = Field(
        None, ge=20.0, le=200.0,
        description="Diastolic blood pressure (mmHg)"
    )
    pain: Optional[Union[int, float, str]] = Field(
        None,
        description="Pain score (0-10 or clinical string e.g. 'unable', 'critical', 'ett')"
    )

    # Demographics & Presentation
    gender: Optional[str] = Field(
        None,
        description="Patient gender (e.g. 'M', 'F', 'Male', 'Female')"
    )
    arrival_transport: Optional[str] = Field(
        None,
        description="Mode of arrival transport (e.g. 'AMBULANCE', 'WALK IN', 'OTHER')"
    )

    # Chief Complaint
    chiefcomplaint: Optional[str] = Field(
        "",
        description="Chief complaint narrative recorded at triage desk"
    )

    @field_validator("sbp", "dbp", mode="after")
    @classmethod
    def check_bp_sanity(cls, v):
        return v


class TriagePredictionResponse(BaseModel):
    predicted_class: int = Field(..., description="0 = Standard Acuity, 1 = High Acuity")
    class_label: str = Field(..., description="Clinical label name")
    high_acuity_probability: float = Field(..., description="Model probability for High Acuity [ESI 1-2]")
    standard_acuity_probability: float = Field(..., description="Model probability for Standard Acuity [ESI 3-4]")
    model_name: str
    model_version: str
    features_used_count: int
    derived_shock_index: Optional[float] = None
    derived_pulse_pressure: Optional[float] = None
    derived_mean_arterial_pressure: Optional[float] = None
    clinical_safety_notice: str
    research_only_warning: str
