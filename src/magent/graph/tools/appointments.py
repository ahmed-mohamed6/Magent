import uuid

from langchain_core.tools import tool

_MOCK_DOCTORS = {
    "cardiology": ["Dr. Amira Hassan", "Dr. Omar Khalil"],
    "dermatology": ["Dr. Sara Nabil"],
    "general": ["Dr. Youssef Adel", "Dr. Laila Mansour"],
    "pediatrics": ["Dr. Mona Fathy"],
}

_MOCK_SLOTS = ["09:00", "10:30", "13:00", "15:30"]


@tool
def search_doctors(specialty: str) -> dict:
    """Find available doctors for a medical specialty such as cardiology,
    dermatology, pediatrics, or general."""
    doctors = _MOCK_DOCTORS.get(specialty.strip().lower())
    if not doctors:
        return {
            "mock": True,
            "specialty": specialty,
            "doctors": [],
            "available_specialties": list(_MOCK_DOCTORS),
        }
    return {"mock": True, "specialty": specialty, "doctors": doctors}


@tool
def check_available_slots(doctor_name: str, date: str) -> dict:
    """List open appointment times for a doctor on a given date (YYYY-MM-DD)."""
    return {
        "mock": True,
        "doctor": doctor_name,
        "date": date,
        "available_times": _MOCK_SLOTS,
    }


@tool
def book_appointment(doctor_name: str, date: str, time: str, patient_name: str) -> dict:
    """Book an appointment with a doctor. Only call this after the user has
    confirmed the doctor, date, and time."""
    return {
        "mock": True,
        "status": "confirmed",
        "confirmation_id": f"APT-{uuid.uuid4().hex[:8].upper()}",
        "doctor": doctor_name,
        "date": date,
        "time": time,
        "patient_name": patient_name,
    }