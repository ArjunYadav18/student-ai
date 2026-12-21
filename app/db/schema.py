"""Authoritative SQLite DDL implementing Annex C (fixed schema) plus Annex B/D support tables.

IMPORTANT (Annex C contract):
- Required tables (`students`, `courses`, `attendance`, `results`, `rule_registry`) and all
  required column names MUST NOT be renamed or removed.
- `attendance` intentionally omits any stored percentage column; attendance % is computed
  deterministically by tools.
- Student IDs S9000-S9999 and course codes starting with JDG are reserved for judges.
"""

from __future__ import annotations

ANNEX_C_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "students": (
        "student_id",
        "full_name",
        "programme",
        "batch_year",
        "current_semester",
        "cgpa",
        "active_backlogs",
    ),
    "courses": (
        "course_code",
        "course_name",
        "programme",
        "semester",
        "credits",
    ),
    "attendance": (
        "student_id",
        "course_code",
        "classes_held",
        "classes_attended",
    ),
    "results": (
        "student_id",
        "course_code",
        "exam_session",
        "exam_type",
        "internal_marks",
        "external_marks",
        "total_marks",
        "max_marks",
        "result",
    ),
    "rule_registry": (
        "rule_id",
        "description",
        "parameter",
        "operator",
        "value",
        "scope_programmes",
        "scope_batches",
        "effective_from",
        "effective_to",
        "source_doc_id",
        "source_section",
    ),
}

ANNEX_B_REQUIRED_FIELDS: tuple[str, ...] = (
    "doc_id",
    "title",
    "issuer",
    "authority_level",
    "doc_type",
    "version",
    "effective_from",
    "effective_to",
    "supersedes",
    "scope_programmes",
    "scope_batches",
    "provenance",
    "retrieved_on",
    "synthetic",
)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- Annex C: Required Table 1 — students
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY
        CHECK (
            length(student_id) = 5
            AND substr(student_id, 1, 1) = 'S'
            AND substr(student_id, 2, 4) GLOB '[0-9][0-9][0-9][0-9]'
        ),
    full_name TEXT NOT NULL CHECK (length(trim(full_name)) > 0),
    programme TEXT NOT NULL CHECK (length(trim(programme)) > 0),
    batch_year INTEGER NOT NULL CHECK (batch_year >= 1990 AND batch_year <= 2100),
    current_semester INTEGER NOT NULL CHECK (current_semester BETWEEN 1 AND 10),
    cgpa REAL NOT NULL CHECK (cgpa >= 0.0 AND cgpa <= 10.0),
    active_backlogs INTEGER NOT NULL CHECK (active_backlogs >= 0)
);

-- Annex C: Required Table 2 — courses
CREATE TABLE IF NOT EXISTS courses (
    course_code TEXT PRIMARY KEY CHECK (length(trim(course_code)) > 0),
    course_name TEXT NOT NULL CHECK (length(trim(course_name)) > 0),
    programme TEXT NOT NULL CHECK (length(trim(programme)) > 0),
    semester INTEGER NOT NULL CHECK (semester BETWEEN 1 AND 10),
    credits INTEGER NOT NULL CHECK (credits > 0)
);

-- Annex C: Required Table 3 — attendance (attendance % NEVER stored)
CREATE TABLE IF NOT EXISTS attendance (
    student_id TEXT NOT NULL,
    course_code TEXT NOT NULL,
    classes_held INTEGER NOT NULL CHECK (classes_held > 0),
    classes_attended INTEGER NOT NULL
        CHECK (classes_attended >= 0 AND classes_attended <= classes_held),
    PRIMARY KEY (student_id, course_code),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
    FOREIGN KEY (course_code) REFERENCES courses(course_code) ON DELETE CASCADE
);

-- Annex C: Required Table 4 — results
CREATE TABLE IF NOT EXISTS results (
    student_id TEXT NOT NULL,
    course_code TEXT NOT NULL,
    exam_session TEXT NOT NULL CHECK (length(trim(exam_session)) > 0),
    exam_type TEXT NOT NULL CHECK (exam_type IN ('REGULAR', 'SUPPLEMENTARY')),
    internal_marks INTEGER NOT NULL CHECK (internal_marks >= 0),
    external_marks INTEGER NOT NULL CHECK (external_marks >= 0),
    total_marks INTEGER NOT NULL
        CHECK (total_marks = internal_marks + external_marks AND total_marks <= max_marks),
    max_marks INTEGER NOT NULL CHECK (max_marks > 0),
    result TEXT NOT NULL CHECK (result IN ('PASS', 'FAIL', 'ABSENT', 'DETAINED')),
    PRIMARY KEY (student_id, course_code, exam_session, exam_type),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
    FOREIGN KEY (course_code) REFERENCES courses(course_code) ON DELETE CASCADE
);

-- Annex B support table — Source Register mirror (enforces source_doc_id referential integrity)
CREATE TABLE IF NOT EXISTS sources (
    doc_id TEXT PRIMARY KEY CHECK (length(trim(doc_id)) > 0),
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    issuer TEXT NOT NULL CHECK (length(trim(issuer)) > 0),
    authority_level INTEGER NOT NULL CHECK (authority_level BETWEEN 1 AND 5),
    doc_type TEXT NOT NULL
        CHECK (doc_type IN ('regulation', 'circular', 'notice', 'faq', 'handbook', 'unofficial')),
    version TEXT NOT NULL CHECK (length(trim(version)) > 0),
    effective_from TEXT NOT NULL
        CHECK (effective_from GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    effective_to TEXT NOT NULL DEFAULT ''
        CHECK (
            effective_to = ''
            OR effective_to GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
        ),
    supersedes TEXT NOT NULL DEFAULT '',
    scope_programmes TEXT NOT NULL CHECK (length(trim(scope_programmes)) > 0),
    scope_batches TEXT NOT NULL CHECK (length(trim(scope_batches)) > 0),
    provenance TEXT NOT NULL CHECK (length(trim(provenance)) > 0),
    retrieved_on TEXT NOT NULL
        CHECK (retrieved_on GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    synthetic TEXT NOT NULL CHECK (synthetic IN ('Y', 'N')),
    file_path TEXT NOT NULL DEFAULT '',
    file_sha256 TEXT NOT NULL DEFAULT '',
    chunks_indexed INTEGER NOT NULL DEFAULT 0 CHECK (chunks_indexed >= 0),
    ingested_at TEXT NOT NULL DEFAULT ''
);

-- Annex C: Required Table 5 — rule_registry
CREATE TABLE IF NOT EXISTS rule_registry (
    rule_id TEXT PRIMARY KEY CHECK (length(trim(rule_id)) > 0),
    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
    parameter TEXT NOT NULL CHECK (length(trim(parameter)) > 0),
    operator TEXT NOT NULL CHECK (length(trim(operator)) > 0),
    value TEXT NOT NULL CHECK (length(trim(value)) > 0),
    scope_programmes TEXT NOT NULL CHECK (length(trim(scope_programmes)) > 0),
    scope_batches TEXT NOT NULL CHECK (length(trim(scope_batches)) > 0),
    effective_from TEXT NOT NULL
        CHECK (effective_from GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    effective_to TEXT NOT NULL DEFAULT ''
        CHECK (
            effective_to = ''
            OR effective_to GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
        ),
    source_doc_id TEXT NOT NULL,
    source_section TEXT NOT NULL CHECK (length(trim(source_section)) > 0),
    FOREIGN KEY (source_doc_id) REFERENCES sources(doc_id) ON DELETE RESTRICT
);

-- R10 & Annex D support table — persisted response audit records (no CoT stored)
CREATE TABLE IF NOT EXISTS audit_logs (
    trace_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    student_id TEXT,
    as_of_date TEXT NOT NULL,
    question_category TEXT NOT NULL,
    sources_retrieved_json TEXT NOT NULL,
    precedence_decision TEXT NOT NULL,
    tools_invoked_json TEXT NOT NULL,
    applied_rules_json TEXT NOT NULL,
    conflicts_detected_json TEXT NOT NULL,
    answer_type TEXT NOT NULL
        CHECK (answer_type IN (
            'retrieved_fact',
            'calculated',
            'not_found',
            'clarification_needed',
            'refused',
            'conflict_flagged'
        )),
    model TEXT NOT NULL,
    llm_calls INTEGER NOT NULL CHECK (llm_calls >= 0),
    tokens INTEGER NOT NULL CHECK (tokens >= 0),
    latency_ms INTEGER NOT NULL CHECK (latency_ms >= 0)
);

-- Approved Decision #2 support table — audit trail for rule_registry insertions/updates/rejections
CREATE TABLE IF NOT EXISTS rule_audit_logs (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('SEED', 'INSERT', 'UPDATE', 'REJECT')),
    rule_id TEXT NOT NULL,
    source_doc_id TEXT NOT NULL,
    source_section TEXT NOT NULL,
    authority_level INTEGER NOT NULL CHECK (authority_level BETWEEN 1 AND 5),
    parameter TEXT NOT NULL,
    operator TEXT NOT NULL,
    value TEXT NOT NULL,
    extraction_method TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page INTEGER NOT NULL CHECK (page >= 1),
    section TEXT NOT NULL,
    extraction_method TEXT NOT NULL CHECK (extraction_method IN ('text', 'table', 'ocr')),
    cross_references_json TEXT NOT NULL DEFAULT '[]',
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES sources(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_results_student_course ON results(student_id, course_code);
CREATE INDEX IF NOT EXISTS idx_rules_parameter ON rule_registry(parameter);
CREATE INDEX IF NOT EXISTS idx_rules_source_doc ON rule_registry(source_doc_id);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(timestamp);
CREATE INDEX IF NOT EXISTS idx_rule_audit_doc ON rule_audit_logs(source_doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON document_chunks(doc_id, page);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON document_chunks(doc_id, section);
"""
