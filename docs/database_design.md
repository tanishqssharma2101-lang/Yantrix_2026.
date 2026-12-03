# UNIVEX AI — Database Design & Dynamic Schema Discovery

> Generated from live read-only inspection of `data/university_intelligence.db` (`PRAGMA integrity_check = ok`).
> Note: At runtime, UNIVEX AI **never** hardcodes this schema — `SchemaManager` & `DatabaseInspector` discover all tables, columns, keys, relationships, and row counts dynamically via SQLite introspection.

## Database Summary

- **Engine**: SQLite 3 (read-only URI `file:...?mode=ro`)
- **Tables**: 6 domain tables
- **Total Records**: 2,759 rows across 6 tables

| Table | Rows | Primary Key | Foreign Keys | Description |
| --- | ---: | --- | --- | --- |
| `students` | 250 | `student_id` (TEXT) | — | Student profiles (`full_name`, `department`, `semester`, `email`, `admission_year`) |
| `courses` | 9 | `course_id` (TEXT) | — | Course catalog (`course_name`, `faculty_name`, `department`) |
| `enrollments` | 750 | `enrollment_id` (INTEGER) | `student_id -> students`, `course_id -> courses` | Student course enrollments (`academic_year`) |
| `assessments` | 750 | `assessment_id` (INTEGER) | `student_id -> students`, `course_id -> courses` | Marks (`internal_marks`, `exam_marks`, `assignment_score`) |
| `attendance` | 750 | `attendance_id` (INTEGER) | `student_id -> students`, `course_id -> courses` | Class attendance (`classes_attended`, `total_classes`) |
| `fee_payments` | 250 | `payment_id` (INTEGER) | `student_id -> students` | Fee status (`total_fees`, `amount_paid`, `due_date`, `payment_status`) |

## Entity-Relationship Diagram

```mermaid
erDiagram
    students ||--o{ enrollments : "enrolls in"
    courses ||--o{ enrollments : "has"
    students ||--o{ assessments : "receives"
    courses ||--o{ assessments : "graded in"
    students ||--o{ attendance : "tracks"
    courses ||--o{ attendance : "recorded for"
    students ||--o{ fee_payments : "pays"

    students {
        TEXT student_id PK
        TEXT full_name
        TEXT department
        INTEGER semester
        TEXT email
        INTEGER admission_year
    }
    courses {
        TEXT course_id PK
        TEXT course_name
        TEXT faculty_name
        TEXT department
    }
    enrollments {
        INTEGER enrollment_id PK
        TEXT student_id FK
        TEXT course_id FK
        TEXT academic_year
    }
    assessments {
        INTEGER assessment_id PK
        TEXT student_id FK
        TEXT course_id FK
        REAL internal_marks
        REAL exam_marks
        REAL assignment_score
    }
    attendance {
        INTEGER attendance_id PK
        TEXT student_id FK
        TEXT course_id FK
        INTEGER classes_attended
        INTEGER total_classes
    }
    fee_payments {
        INTEGER payment_id PK
        TEXT student_id FK
        REAL total_fees
        REAL amount_paid
        TEXT due_date
        TEXT payment_status
    }
```

## Discovered Domain Distributions (Inspection Snapshot)

- **Departments (`students` / `courses`)**:
  - `BCA`: 84 students, 3 courses (`C101` Database Management Systems, `C102` Python Programming, `C103` Computer Networks)
  - `BSc Data Science`: 84 students, 3 courses (`C201` Statistics for Data Science, `C202` Machine Learning, `C203` Data Visualization)
  - `MCA`: 82 students, 3 courses (`C301` Advanced Database Systems, `C302` Generative AI, `C303` Cloud Computing)
- **Semesters**: `2` (101), `4` (86), `6` (63)
- **Admission Years**: `2023` (64), `2024` (56), `2025` (64), `2026` (66)
- **Academic Year (`enrollments`)**: `'2026-27'` (750 rows; 3 courses per student, 0 cross-department enrollments)
- **Fee Payments**: `'Paid'` (64 rows), `'Partial'` (186 rows), `due_date = '2026-12-15'`
- **Assessment Ranges**: `internal_marks` 5.1–29.0 (avg 18.25), `exam_marks` 10.5–70.0 (avg 41.29), `assignment_score` 20.0–99.8 (avg 59.75)
- **Attendance Ranges**: `classes_attended` 2–39, `total_classes` 30–40, mean attendance ~63.61%
