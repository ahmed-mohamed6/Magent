"""Create Postgres schema and seed ~50 synthetic patients, doctors, notes, docs, labs, and appointments."""

import os
import random
import psycopg
from faker import Faker

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql:///myapp")
fake = Faker()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id SERIAL PRIMARY KEY,
    full_name TEXT NOT NULL,
    dob DATE NOT NULL,
    phone TEXT NOT NULL,
    email TEXT NOT NULL,
    blood_type TEXT NOT NULL,
    allergies TEXT NOT NULL,
    primary_diagnosis TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS doctors (
    doctor_id SERIAL PRIMARY KEY,
    full_name TEXT NOT NULL,
    specialty TEXT NOT NULL,
    department TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS appointments (
    appointment_id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(patient_id),
    doctor_id INT REFERENCES doctors(doctor_id),
    scheduled_at TIMESTAMP NOT NULL,
    status TEXT NOT NULL DEFAULT 'scheduled'
);

CREATE TABLE IF NOT EXISTS lab_results (
    lab_id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(patient_id),
    test_name TEXT NOT NULL,
    result_value TEXT NOT NULL,
    unit TEXT NOT NULL,
    is_abnormal BOOLEAN NOT NULL DEFAULT FALSE,
    collected_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS clinical_notes (
    note_id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(patient_id),
    doctor_id INT REFERENCES doctors(doctor_id),
    note_type TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(patient_id),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Safe sink table for send_message / send_email (no real emails/SMS sent)
CREATE TABLE IF NOT EXISTS outbound_messages (
    msg_id SERIAL PRIMARY KEY,
    channel TEXT NOT NULL,
    recipient TEXT NOT NULL,
    subject TEXT,
    body TEXT NOT NULL,
    sent_at TIMESTAMP NOT NULL DEFAULT NOW()
);
"""


def seed(n_patients: int = 50, n_doctors: int = 10, reset: bool = False) -> None:
    specialties = ["Cardiology", "Endocrinology", "General Practice", "Neurology", "Pulmonology"]
    diagnoses = ["Hypertension", "Type 2 Diabetes", "Asthma", "Migraine", "Healthy / Routine"]
    allergies_pool = ["None", "Penicillin", "Sulfa drugs", "Peanuts", "Latex"]
    blood_types = ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]
    lab_tests = [
        ("HbA1c", "%", lambda: f"{random.uniform(4.8, 9.2):.1f}"),
        ("LDL Cholesterol", "mg/dL", lambda: str(random.randint(70, 190))),
        ("Hemoglobin", "g/dL", lambda: f"{random.uniform(11.0, 16.5):.1f}"),
        ("TSH", "mIU/L", lambda: f"{random.uniform(0.4, 5.5):.2f}"),
    ]

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
            if reset:
                cur.execute(
                    "TRUNCATE outbound_messages, documents, clinical_notes, "
                    "lab_results, appointments, doctors, patients RESTART IDENTITY CASCADE"
                )

            cur.execute("SELECT COUNT(*) FROM patients")
            if cur.fetchone()[0] > 0:
                print("Database already seeded. Pass reset=True to re-seed.")
                return

            doctor_ids: list[int] = []
            for _ in range(n_doctors):
                spec = random.choice(specialties)
                cur.execute(
                    "INSERT INTO doctors (full_name, specialty, department) VALUES (%s, %s, %s) RETURNING doctor_id",
                    (f"Dr. {fake.name()}", spec, f"{spec} Dept"),
                )
                doctor_ids.append(cur.fetchone()[0])

            for _ in range(n_patients):
                cur.execute(
                    """
                    INSERT INTO patients (full_name, dob, phone, email, blood_type, allergies, primary_diagnosis)
                    VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING patient_id
                    """,
                    (
                        fake.name(),
                        fake.date_of_birth(minimum_age=18, maximum_age=85),
                        fake.phone_number(),
                        fake.email(),
                        random.choice(blood_types),
                        random.choice(allergies_pool),
                        random.choice(diagnoses),
                    ),
                )
                pid = cur.fetchone()[0]
                did = random.choice(doctor_ids)

                for test_name, unit, val_fn in random.sample(lab_tests, 2):
                    cur.execute(
                        """
                        INSERT INTO lab_results (patient_id, test_name, result_value, unit, is_abnormal, collected_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (pid, test_name, val_fn(), unit, random.choice([True, False]), fake.date_time_this_year()),
                    )

                cur.execute(
                    "INSERT INTO clinical_notes (patient_id, doctor_id, note_type, content) VALUES (%s, %s, %s, %s)",
                    (pid, did, "Progress Note", f"Patient reports stable symptoms. {fake.sentence(nb_words=15)}"),
                )
                cur.execute(
                    "INSERT INTO documents (patient_id, title, content) VALUES (%s, %s, %s)",
                    (pid, "Referral Letter", f"To specialist: please evaluate patient #{pid}. {fake.sentence(nb_words=12)}"),
                )

                appt_time = fake.date_time_between(start_date="now", end_date="+30d").replace(minute=0, second=0)
                cur.execute(
                    "INSERT INTO appointments (patient_id, doctor_id, scheduled_at, status) VALUES (%s, %s, %s, 'scheduled')",
                    (pid, did, appt_time),
                )

        conn.commit()
    print(f"Seeded {n_patients} patients, {n_doctors} doctors, labs, notes, docs, and appointments.")


if __name__ == "__main__":
    seed()
