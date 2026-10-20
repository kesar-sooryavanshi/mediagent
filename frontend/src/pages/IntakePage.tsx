import React, { useState } from 'react';
import {
  UserPlus, CheckCircle2,
  ArrowRight, ArrowLeft, Sparkles, AlertCircle
} from 'lucide-react';
import { api } from '../services/api';
import type { IntakePayload } from '../types';

interface IntakePageProps {
  onCaseCreated: (caseId: string) => void;
}

export const IntakePage: React.FC<IntakePageProps> = ({ onCaseCreated }) => {
  const [step, setStep] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [formData, setFormData] = useState<IntakePayload>({
    patient_age: '',
    patient_gender: 'Female',
    language: 'English',
    encounter_type: 'Emergency Department',
    consent_given: true,
    chief_complaint: '',
    symptoms: '',
    onset_duration: '',
    severity: '',
    symptom_progression: '',
    medical_history: '',
    medications: '',
    allergies: '',
    vitals: {
      temperature: undefined,
      temp_unit: '°C',
      heart_rate: undefined,
      systolic_bp: undefined,
      diastolic_bp: undefined,
      respiratory_rate: undefined,
      spo2: undefined,
      measurement_time: 'At Triage',
      measurement_source: 'Triage Nurse'
    }
  });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formData.chief_complaint || !formData.symptoms) {
      setError('Please provide chief complaint and symptom details before submitting.');
      return;
    }

    try {
      setLoading(true);
      setError(null);
      const newCase = await api.createCase(formData);
      onCaseCreated(newCase.id);
    } catch (err: any) {
      setError(err.message || 'Failed to submit patient intake case.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h1 className="text-xl font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <UserPlus className="w-5 h-5 text-slate-400" />
            Patient Clinical Intake & Triage Registration
          </h1>
          <p className="text-xs text-slate-500 mt-1">
            Standard OLDCARTS clinical intake protocol with real-time multi-agent triage assessment.
          </p>
        </div>
      </div>

      {/* Progress Steps Header */}
      <div className="flex items-center justify-between border-b border-slate-200 pb-3 overflow-x-auto gap-2">
        {[
          { num: 1, label: 'Demographics' },
          { num: 2, label: 'Presenting Concern' },
          { num: 3, label: 'Medical History' },
          { num: 4, label: 'Vital Signs' },
          { num: 5, label: 'Review & Submit' },
        ].map((s) => (
          <button
            key={s.num}
            type="button"
            onClick={() => setStep(s.num)}
            className={`flex items-center gap-2 text-xs font-medium pb-2 border-b-2 transition-colors shrink-0 ${
              step === s.num
                ? 'border-sky-600 text-sky-700 font-semibold'
                : step > s.num
                ? 'border-emerald-500 text-emerald-600'
                : 'border-transparent text-slate-400 hover:text-slate-600'
            }`}
          >
            <span
              className={`w-4 h-4 rounded-full flex items-center justify-center text-[10px] font-mono ${
                step === s.num
                  ? 'bg-sky-600 text-white font-bold'
                  : step > s.num
                  ? 'bg-emerald-500 text-white'
                  : 'bg-slate-100 text-slate-400 border border-slate-200'
              }`}
            >
              {s.num}
            </span>
            <span>{s.label}</span>
          </button>
        ))}
      </div>

      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 flex items-center gap-2 text-xs">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Form Steps */}
      <form onSubmit={handleSubmit} className="gh-card p-6 space-y-6">
        {step === 1 && (
          <div className="space-y-4 text-xs">
            <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
              1. Patient Demographics & Encounter Details
            </h3>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-slate-500 font-medium mb-1">Patient Age (Years)</label>
                <input
                  type="number"
                  min="0"
                  max="125"
                  value={formData.patient_age}
                  onChange={(e) => setFormData({ ...formData, patient_age: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. 54"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Biological Sex / Gender</label>
                <select
                  value={formData.patient_gender}
                  onChange={(e) => setFormData({ ...formData, patient_gender: e.target.value })}
                  className="gh-input"
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                  <option value="Other">Other / Unspecified</option>
                </select>
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Primary Language</label>
                <input
                  type="text"
                  value={formData.language}
                  onChange={(e) => setFormData({ ...formData, language: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. English, Spanish"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Encounter Location</label>
                <input
                  type="text"
                  value={formData.encounter_type}
                  onChange={(e) => setFormData({ ...formData, encounter_type: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. Emergency Department, Urgent Care"
                />
              </div>
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-4 text-xs">
            <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
              2. Presenting Concern & OLDCARTS Symptoms
            </h3>

            <div>
              <label className="block text-slate-500 font-medium mb-1">
                Chief Complaint <span className="text-red-500">*</span>
              </label>
              <input
                type="text"
                required
                value={formData.chief_complaint}
                onChange={(e) => setFormData({ ...formData, chief_complaint: e.target.value })}
                className="gh-input"
                placeholder="e.g. Acute substernal chest pressure, shortness of breath, acute right flank pain..."
              />
            </div>

            <div>
              <label className="block text-slate-500 font-medium mb-1">
                Detailed Symptoms & History of Present Illness <span className="text-red-500">*</span>
              </label>
              <textarea
                required
                rows={4}
                value={formData.symptoms}
                onChange={(e) => setFormData({ ...formData, symptoms: e.target.value })}
                className="gh-input font-normal"
                placeholder="Describe onset, location, duration, character, radiation, relieving/aggravating factors, associated nausea, fever, or diaphoresis..."
              />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="block text-slate-500 font-medium mb-1">Onset & Duration</label>
                <input
                  type="text"
                  value={formData.onset_duration}
                  onChange={(e) => setFormData({ ...formData, onset_duration: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. 45 minutes ago, 3 days"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Reported Pain Severity (0-10)</label>
                <input
                  type="text"
                  value={formData.severity}
                  onChange={(e) => setFormData({ ...formData, severity: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. 8/10"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Symptom Progression</label>
                <input
                  type="text"
                  value={formData.symptom_progression}
                  onChange={(e) => setFormData({ ...formData, symptom_progression: e.target.value })}
                  className="gh-input"
                  placeholder="e.g. Worsening, Constant, Intermittent"
                />
              </div>
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="space-y-4 text-xs">
            <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
              3. Relevant Medical History, Medications & Allergies
            </h3>

            <div>
              <label className="block text-slate-500 font-medium mb-1">Known Medical Conditions / Comorbidities</label>
              <textarea
                rows={2}
                value={formData.medical_history}
                onChange={(e) => setFormData({ ...formData, medical_history: e.target.value })}
                className="gh-input"
                placeholder="e.g. Hypertension, Type 2 Diabetes, Prior Myocardial Infarction, Asthma..."
              />
            </div>

            <div>
              <label className="block text-slate-500 font-medium mb-1">Current Medications</label>
              <input
                type="text"
                value={formData.medications}
                onChange={(e) => setFormData({ ...formData, medications: e.target.value })}
                className="gh-input"
                placeholder="e.g. Lisinopril 10mg daily, Metformin 500mg BD, Albuterol inhaler"
              />
            </div>

            <div>
              <label className="block text-slate-500 font-medium mb-1">Known Drug Allergies</label>
              <input
                type="text"
                value={formData.allergies}
                onChange={(e) => setFormData({ ...formData, allergies: e.target.value })}
                className="gh-input"
                placeholder="e.g. Penicillin, Latex, NKDA (No Known Drug Allergies)"
              />
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="space-y-4 text-xs">
            <div className="pb-2 border-b border-slate-100 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">4. Objective Vital Signs</h3>
              <span className="text-[11px] text-slate-400">Leave unmeasured vitals blank</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div>
                <label className="block text-slate-500 font-medium mb-1">Heart Rate (bpm)</label>
                <input
                  type="number"
                  value={formData.vitals?.heart_rate ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, heart_rate: e.target.value ? parseInt(e.target.value, 10) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 78"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Systolic BP (mmHg)</label>
                <input
                  type="number"
                  value={formData.vitals?.systolic_bp ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, systolic_bp: e.target.value ? parseInt(e.target.value, 10) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 120"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Diastolic BP (mmHg)</label>
                <input
                  type="number"
                  value={formData.vitals?.diastolic_bp ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, diastolic_bp: e.target.value ? parseInt(e.target.value, 10) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 80"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Oxygen Saturation (SpO2 %)</label>
                <input
                  type="number"
                  step="0.1"
                  value={formData.vitals?.spo2 ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, spo2: e.target.value ? parseFloat(e.target.value) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 98.0"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Body Temperature (°C)</label>
                <input
                  type="number"
                  step="0.1"
                  value={formData.vitals?.temperature ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, temperature: e.target.value ? parseFloat(e.target.value) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 37.0"
                />
              </div>

              <div>
                <label className="block text-slate-500 font-medium mb-1">Respiratory Rate (breaths/min)</label>
                <input
                  type="number"
                  value={formData.vitals?.respiratory_rate ?? ''}
                  onChange={(e) =>
                    setFormData({
                      ...formData,
                      vitals: { ...formData.vitals, respiratory_rate: e.target.value ? parseInt(e.target.value, 10) : undefined },
                    })
                  }
                  className="gh-input font-mono"
                  placeholder="e.g. 16"
                />
              </div>
            </div>
          </div>
        )}

        {step === 5 && (
          <div className="space-y-4 text-xs">
            <h3 className="text-sm font-semibold text-slate-900 pb-2 border-b border-slate-100">
              5. Review Case Intake Before AI Engine Submission
            </h3>

            <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 space-y-2 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <p><span className="text-slate-500">Chief Complaint:</span> <span className="font-semibold text-slate-900">{formData.chief_complaint || 'None'}</span></p>
                <p><span className="text-slate-500">Demographics:</span> <span className="font-semibold text-slate-900">{formData.patient_age ? `${formData.patient_age}yo` : 'Age unrecorded'} {formData.patient_gender}</span></p>
                <p><span className="text-slate-500">Onset/Duration:</span> <span className="text-slate-700">{formData.onset_duration || 'Unspecified'}</span></p>
                <p><span className="text-slate-500">Severity:</span> <span className="text-slate-700">{formData.severity || 'Unspecified'}</span></p>
              </div>

              <p><span className="text-slate-500">Symptoms:</span> <span className="text-slate-700">{formData.symptoms}</span></p>
              <p><span className="text-slate-500">History:</span> <span className="text-slate-700">{formData.medical_history || 'None reported'}</span></p>
              <p><span className="text-slate-500">Vitals:</span> <span className="text-slate-700 font-mono">{
                formData.vitals && (formData.vitals.heart_rate || formData.vitals.systolic_bp || formData.vitals.spo2)
                  ? `HR: ${formData.vitals.heart_rate || 'N/A'}, BP: ${formData.vitals.systolic_bp || 'N/A'}/${formData.vitals.diastolic_bp || 'N/A'}, SpO2: ${formData.vitals.spo2 || 'N/A'}%`
                  : 'No vitals entered'
              }</span></p>
            </div>

            <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-emerald-700 text-xs flex items-center gap-2">
              <Sparkles className="w-4 h-4 shrink-0 text-emerald-500" />
              <span>Submitting this case will immediately orchestrate the multi-agent clinical triage pipeline.</span>
            </div>
          </div>
        )}

        {/* Navigation Buttons */}
        <div className="flex items-center justify-between border-t border-slate-100 pt-4">
          {step > 1 ? (
            <button
              type="button"
              onClick={() => setStep(step - 1)}
              className="gh-btn-secondary text-xs flex items-center gap-1.5"
            >
              <ArrowLeft className="w-3.5 h-3.5" /> Previous
            </button>
          ) : <div />}

          {step < 5 ? (
            <button
              type="button"
              onClick={() => setStep(step + 1)}
              className="gh-btn-primary text-xs flex items-center gap-1.5"
            >
              Next Step <ArrowRight className="w-3.5 h-3.5" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={loading}
              className="gh-btn-primary text-xs font-semibold flex items-center gap-2"
            >
              {loading ? 'Submitting & Executing Agents...' : 'Submit Patient Intake & Run Clinical Assessment Engine'}
              <CheckCircle2 className="w-4 h-4" />
            </button>
          )}
        </div>
      </form>
    </div>
  );
};
