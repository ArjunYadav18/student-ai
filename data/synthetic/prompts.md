# Verbatim LLM Prompts Used for Synthetic Student Data Generation

- **Model:** `llama3.1:8b` (local Ollama)
- **Temperature:** `0.1`
- **Seed:** `42`
- **Total LLM Calls:** `7`
- **Total Tokens:** `8753`
- **Generated At:** `2026-12-21T11:18:45.177424+00:00`

## System Prompt
```text
You are a synthetic academic dataset generator for Delhi Technological University (DTU). Generate ONLY 100% fictional Indian student records. NEVER use real people, student IDs S9000-S9999, or course codes starting with JDG. Return ONLY valid compact JSON matching the exact schema.
```

## Prompt 1 — Official DTU 2025 Courses (`courses.csv`)
```text
Return JSON: {"courses": [{"course_code": str, "course_name": str, "programme": str, "semester": int, "credits": int}]}.
Produce exactly these 10 official DTU 2025 B.Tech courses:
B.Tech CSE (6 courses, 4 credits each): CS104 "Data Structures" (sem 2), CS201 "Digital Logic Design" (sem 3), CS203 "Object Oriented Programming Concepts" (sem 3), CS205 "Design and Analysis of Algorithms" (sem 3), CS207 "Operating Systems Design" (sem 3), CS210 "Database Management Systems" (sem 4).
B.Tech CSE (DSA) (4 courses, 4 credits each): DA201 "Linear Algebra" (sem 3), DA203 "Foundation to Data Science and Analytics" (sem 3), DA204 "Big Data Analytics" (sem 4), DA207 "Foundations in Machine Learning" (sem 3).
```

## Prompt 2 — B.Tech CSE Students (`S1001`–`S1016`)
```text
Return JSON: {"students": [{"student_id": str, "full_name": str, "programme": "B.Tech CSE", "batch_year": int, "current_semester": int, "cgpa": float, "active_backlogs": int}]}.
Generate exactly 16 fictional Indian students with student_id S1001 through S1016.
S1001-S1008: batch_year=2023, current_semester=6. S1009-S1016: batch_year=2024, current_semester=4.
Exact edge cases:
- S1001: cgpa=8.10, active_backlogs=0
- S1002: cgpa=7.60, active_backlogs=0
- S1003: cgpa=6.80, active_backlogs=1
- S1004: cgpa=6.20, active_backlogs=1
- S1005: cgpa=7.00, active_backlogs=0
- S1006: cgpa=5.95, active_backlogs=2
- S1007: cgpa=5.60, active_backlogs=3
- S1008: cgpa=7.45, active_backlogs=1
- S1009: cgpa=7.50, active_backlogs=1
- S1010: cgpa=8.00, active_backlogs=0
- S1011-S1016: cgpa between 6.30 and 9.30, active_backlogs=0.
```

## Prompt 3 — B.Tech CSE (DSA) Students (`S1017`–`S1032`)
```text
Return JSON: {"students": [{"student_id": str, "full_name": str, "programme": "B.Tech CSE (DSA)", "batch_year": int, "current_semester": int, "cgpa": float, "active_backlogs": int}]}.
Generate exactly 16 fictional Indian students with student_id S1017 through S1032.
S1017-S1024: batch_year=2023, current_semester=6. S1025-S1032: batch_year=2024, current_semester=4.
Exact edge cases:
- S1020: cgpa=7.00, active_backlogs=0
- S1023: cgpa=6.35, active_backlogs=2
- S1026: cgpa=7.85, active_backlogs=0
- All other students: unique fictional Indian names, cgpa between 6.10 and 9.40, active_backlogs=0.
```

## Prompt 4A — B.Tech CSE Attendance Records
```text
Return JSON: {"attendance": [{"student_id": str, "course_code": str, "classes_held": int, "classes_attended": int}]}.
Generate exactly 18 rows with classes_held=40:
- One row in CS104 for EVERY student S1001 through S1016 (16 rows)
- Plus S1001 in CS205 (classes_held=40, classes_attended=34) and S1006 in CS205 (classes_held=40, classes_attended=31).
Exact CS104 edge cases:
- S1001, CS104: classes_held=40, classes_attended=30 (EXACT 75.0%)
- S1002, CS104: classes_held=40, classes_attended=29 (72.5%, ONE CLASS BELOW 75%)
- S1004, CS104: classes_held=40, classes_attended=22 (55.0%, DETAINED)
- S1010, CS104: classes_held=40, classes_attended=31 (77.5%, batch 2024)
- All other CS104 rows: classes_attended between 30 and 38.
```

## Prompt 4B — B.Tech CSE (DSA) Attendance Records
```text
Return JSON: {"attendance": [{"student_id": str, "course_code": str, "classes_held": int, "classes_attended": int}]}.
Generate exactly 17 rows with classes_held=40:
- One row in DA201 for EVERY student S1017 through S1032 (16 rows)
- Plus S1023 in DA203 (classes_held=40, classes_attended=32).
Exact DA201 edge cases:
- S1017, DA201: classes_held=40, classes_attended=30 (exact 75.0%)
- S1026, DA201: classes_held=40, classes_attended=31 (77.5%, batch 2024)
- All other DA201 rows: classes_attended between 30 and 39.
```

## Prompt 5A — B.Tech CSE Exam Results
```text
Return JSON: {"results": [{"student_id": str, "course_code": str, "exam_session": "2026-MAY", "exam_type": "REGULAR", "internal_marks": int, "external_marks": int, "total_marks": int, "max_marks": 100, "result": "PASS"|"FAIL"|"ABSENT"|"DETAINED"}]}.
Generate exactly 18 rows (one in CS104 for every student S1001..S1016, plus S1006 in CS205 and S1007 in CS205).
STRICT RULES: total_marks = internal_marks + external_marks; PASS >= 35; FAIL < 35; ABSENT/DETAINED have external_marks = 0.
Exact edge cases:
- S1003, CS104: internal=16, external=18, total=34, result="FAIL" (1 mark below DTU 35 pass mark)
- S1004, CS104: internal=14, external=0, total=14, result="DETAINED"
- S1006, CS104: internal=12, external=16, total=28, result="FAIL"
- S1006, CS205: internal=11, external=15, total=26, result="FAIL"
- S1007, CS104: internal=10, external=14, total=24, result="FAIL"
- S1007, CS205: internal=11, external=13, total=24, result="FAIL"
- S1008, CS104: internal=15, external=17, total=32, result="FAIL"
- S1009, CS104: internal=22, external=0, total=22, result="ABSENT"
- S1001, S1002, S1005, S1010..S1016 in CS104: result="PASS", internal 22-38, external 32-54, total = internal + external.
```

## Prompt 5B — B.Tech CSE (DSA) Exam Results
```text
Return JSON: {"results": [{"student_id": str, "course_code": str, "exam_session": "2026-MAY", "exam_type": "REGULAR", "internal_marks": int, "external_marks": int, "total_marks": int, "max_marks": 100, "result": "PASS"|"FAIL"|"ABSENT"|"DETAINED"}]}.
Generate exactly 17 rows (one in DA201 for every student S1017..S1032, plus S1023 in DA203).
STRICT RULES: total_marks = internal_marks + external_marks; PASS >= 35; FAIL < 35.
- S1023, DA201: internal=14, external=16, total=30, result="FAIL"
- S1023, DA203: internal=12, external=15, total=27, result="FAIL"
- All other students S1017..S1032 (except S1023) in DA201: result="PASS", internal 22-38, external 32-52, total = internal + external.
```
