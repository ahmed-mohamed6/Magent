from langchain_core.tools import tool

_MOCK_MEDICATIONS = {
    "paracetamol": {
        "used_for": "Mild to moderate pain and fever.",
        "precautions": "Do not exceed the maximum daily amount on the label. "
        "Check other products for the same ingredient. Excess can harm the liver.",
    },
    "ibuprofen": {
        "used_for": "Pain, inflammation, and fever.",
        "precautions": "Usually taken with food. Not suitable for everyone, e.g. "
        "people with stomach ulcers, kidney problems, or certain heart conditions.",
    },
    "amoxicillin": {
        "used_for": "Certain bacterial infections (prescription only).",
        "precautions": "Tell your doctor about any penicillin allergy. "
        "Complete the course as prescribed.",
    },
}


@tool
def get_medication_info(medication_name: str) -> dict:
    """Look up general information about a medication: what it is used for and
    common precautions. Does not provide personal dosing advice."""
    info = _MOCK_MEDICATIONS.get(medication_name.strip().lower())
    if not info:
        return {
            "mock": True,
            "medication": medication_name,
            "found": False,
            "note": "No information available. Ask a pharmacist or doctor.",
        }
    return {"mock": True, "medication": medication_name, "found": True, **info}