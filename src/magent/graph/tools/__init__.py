# src/magent/tools/__init__.py
from src.magent.graph.tools.appointments import book_appointment, check_available_slots, search_doctors
from src.magent.graph.tools.medications import get_medication_info

ALL_TOOLS = [
    search_doctors,
    check_available_slots,
    book_appointment,
    get_medication_info,
]