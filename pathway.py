"""
Simulated Clinical Pathway Generator.
Generates structured, rule-based 5-stage clinical care pathways driven by real-time model inference.
Contains reference intervals sourced from clinical guidelines and realistic turnaround data.

Disclaimer: This is a simulated, rule-based demonstration for research/educational purposes only.
It is not a medical diagnosis or treatment plan.
"""

from typing import Any, Dict, List, Optional


GENERAL_TREATMENT_CATEGORIES = [
    "Surgical Oncology (e.g. Lumpectomy / Breast-Conserving Surgery, Mastectomy)",
    "Radiation Oncology (Whole-Breast / Partial-Breast External Beam)",
    "Systemic Chemotherapy (Neoadjuvant or Adjuvant Regimens)",
    "Endocrine / Hormone Receptor Therapy (ER+/PR+ Targeted Agents)",
    "Targeted Biological Therapies (e.g. HER2-Directed Monoclonal Antibodies)",
]


def generate_care_pathway(
    risk_tier: str,
    confidence: float,
    predicted_class: Optional[str] = None,
    source_modality: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generates a 5-stage rule-based simulated clinical care pathway based on model output.
    
    Stages:
      1. Screening/Referral
      2. Diagnostic Imaging
      3. Biopsy
      4. Pathology Report
      5. Treatment Planning
    """
    norm_tier = (risk_tier or "").lower()
    norm_class = (predicted_class or "").lower()
    is_histo = (source_modality or "").lower() == "histopathology"

    # Determine if clinical escalation is indicated
    if norm_class in ["benign", "normal"] or norm_tier.startswith("low risk"):
        is_high_or_moderate = False
    elif "malignant" in norm_class or "high" in norm_tier or "suspicion" in norm_tier:
        is_high_or_moderate = True
    elif "moderate risk" in norm_tier and "low-to-moderate" not in norm_tier:
        is_high_or_moderate = True
    elif "low-to-moderate" in norm_tier:
        is_high_or_moderate = False
    else:
        is_high_or_moderate = (confidence >= 0.5 and norm_class not in ["normal", "benign"])

    if is_histo:
        # Histopathology slide already acquired & analyzed -> Stages 1, 2, 3, 4 are completed!
        escalation_level = "High / Moderate Risk (Pathology Confirmed)" if is_high_or_moderate else "Low Risk / Benign (Pathology Confirmed)"
        stages = [
            {
                "stage_number": 1,
                "name": "Screening/Referral",
                "status": "completed",
                "typical_duration": "Completed (Baseline)",
                "description": "Initial clinical mammographic screening and symptom referral completed.",
            },
            {
                "stage_number": 2,
                "name": "Diagnostic Imaging",
                "status": "completed",
                "typical_duration": "Completed (Diagnostic Workup)",
                "description": "High-resolution diagnostic imaging and target lesion localization completed prior to biopsy.",
            },
            {
                "stage_number": 3,
                "name": "Biopsy",
                "status": "completed",
                "typical_duration": "Completed (Biopsy Harvested)",
                "description": "Image-guided tissue sampling / core needle biopsy completed; specimen submitted for pathology.",
            },
            {
                "stage_number": 4,
                "name": "Pathology Report",
                "status": "completed",
                "typical_duration": "Completed (BreakHis Slide AI)",
                "description": (
                    f"Digital histopathological slide classification completed: {predicted_class or ('Malignant' if is_high_or_moderate else 'Benign')} "
                    f"({confidence * 100:.1f}% confidence). "
                    + (
                        "Tissue analysis demonstrates cellular atypia and invasive architectural disruption. Formal multidisciplinary consultation indicated."
                        if is_high_or_moderate
                        else "Microscopic analysis demonstrates benign architectural organization without malignant invasion. Routine preventive surveillance indicated."
                    )
                ),
            },
            {
                "stage_number": 5,
                "name": "Treatment Planning",
                "status": "recommended" if is_high_or_moderate else "not_indicated",
                "typical_duration": "~2-3 weeks average to initiation" if is_high_or_moderate else "Not indicated",
                "description": (
                    "Multidisciplinary tumor board consultation with surgical oncology, medical oncology, "
                    "and radiation oncology to establish an individualized clinical management protocol."
                    if is_high_or_moderate
                    else "Active oncologic treatment planning is not indicated. Patient continues routine clinical surveillance."
                ),
                **({
                    "general_treatment_categories": GENERAL_TREATMENT_CATEGORIES,
                    "categories_label": "General Clinical Modalities (Reference Overview Only)",
                } if is_high_or_moderate else {}),
            },
        ]
    elif is_high_or_moderate:
        escalation_level = "High / Moderate Risk"
        stages = [
            {
                "stage_number": 1,
                "name": "Screening/Referral",
                "status": "completed",
                "typical_duration": "Completed (Baseline)",
                "description": (
                    "Initial mammographic screening and quantitative AI feature extraction completed. "
                    "Findings indicate elevated risk profile requiring formal clinical referral."
                ),
            },
            {
                "stage_number": 2,
                "name": "Diagnostic Imaging",
                "status": "recommended",
                "typical_duration": "~5-7 business days average",
                "description": (
                    "Diagnostic workup recommended: High-resolution bilateral diagnostic mammography, "
                    "focused targeted ultrasound, and optional contrast-enhanced breast MRI to evaluate lesion margins."
                ),
            },
            {
                "stage_number": 3,
                "name": "Biopsy",
                "status": "recommended",
                "typical_duration": "~5-7 business days average",
                "description": (
                    "Image-guided histological sampling recommended: Core needle biopsy (CNB) or vacuum-assisted "
                    "biopsy under ultrasound or stereotactic guidance for definitive tissue diagnosis."
                ),
            },
            {
                "stage_number": 4,
                "name": "Pathology Report",
                "status": "recommended",
                "typical_duration": "~3-7 business days average",
                "description": (
                    "Comprehensive histopathological assessment: Evaluation of histologic grade (Nottingham system), "
                    "lymphovascular invasion, and biomarker profiling (ER, PR, HER2, and Ki-67)."
                ),
            },
            {
                "stage_number": 5,
                "name": "Treatment Planning",
                "status": "recommended",
                "typical_duration": "~2-3 weeks average to initiation",
                "description": (
                    "Multidisciplinary tumor board consultation with surgical oncology, medical oncology, "
                    "and radiation oncology to establish an individualized clinical management protocol."
                ),
                "general_treatment_categories": GENERAL_TREATMENT_CATEGORIES,
                "categories_label": "General Clinical Modalities (Reference Overview Only)",
            },
        ]
    else:
        escalation_level = "Low Risk / Benign"
        stages = [
            {
                "stage_number": 1,
                "name": "Screening/Referral",
                "status": "completed",
                "typical_duration": "Completed (Routine Screening)",
                "description": (
                    "Initial screening evaluation completed with findings consistent with benign etiology or normal tissue. "
                    "Routine follow-up screening recommended at standard age-appropriate intervals (typically 12-24 months)."
                ),
            },
            {
                "stage_number": 2,
                "name": "Diagnostic Imaging",
                "status": "not_indicated",
                "typical_duration": "Not indicated at current baseline",
                "description": (
                    "Advanced diagnostic imaging (spot compression, breast MRI) is not clinically indicated based on "
                    "current low-risk evaluation, in the absence of new palpable signs or evolving clinical symptoms."
                ),
            },
            {
                "stage_number": 3,
                "name": "Biopsy",
                "status": "not_indicated",
                "typical_duration": "Not indicated",
                "description": (
                    "Invasive tissue biopsy (core needle or surgical) is not recommended given the benign / normal "
                    "classification and absence of high-suspicion morphological characteristics."
                ),
            },
            {
                "stage_number": 4,
                "name": "Pathology Report",
                "status": "not_indicated",
                "typical_duration": "Not indicated",
                "description": (
                    "Histopathological specimen processing is not required as no invasive biopsy was indicated."
                ),
            },
            {
                "stage_number": 5,
                "name": "Treatment Planning",
                "status": "not_indicated",
                "typical_duration": "Not indicated",
                "description": (
                    "Active oncologic treatment planning is not indicated. Patient continues standard preventive surveillance."
                ),
            },
        ]

    return {
        "escalation_level": escalation_level,
        "risk_tier": risk_tier,
        "confidence": round(float(confidence), 4),
        "confidence_percent": f"{confidence * 100:.1f}%",
        "predicted_class": predicted_class or ("Malignant" if is_high_or_moderate else "Benign"),
        "source_modality": source_modality or "general",
        "stages": stages,
        "disclaimer": (
            "This is a simulated, rule-based demonstration for research/educational purposes only. "
            "It is not a medical diagnosis or treatment plan. Any real risk assessment requires evaluation by a licensed physician."
        ),
        "physician_consultation_notice": (
            "Consult a licensed physician: All clinical care pathways require comprehensive diagnostic evaluation, "
            "multidisciplinary specialist review, and formal medical oversight."
        ),
    }
