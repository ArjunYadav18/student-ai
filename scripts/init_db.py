"""Initialize the SQLite database and optionally seed sources and rule_registry."""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.database import db_session, init_db
from app.db.schema import ANNEX_B_REQUIRED_FIELDS


def seed_sources_from_csv(csv_path: Path, db_path: Path) -> int:
    """Upsert rows from Annex B source_register.csv into the SQLite sources table."""
    if not csv_path.exists():
        return 0
    count = 0
    now = datetime.now(timezone.utc).isoformat()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return 0
        missing = [c for c in ANNEX_B_REQUIRED_FIELDS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"source_register.csv missing required Annex B fields: {missing}")

        with db_session(db_path) as conn:
            for row in reader:
                if not row.get("doc_id", "").strip():
                    continue
                conn.execute(
                    """
                    INSERT INTO sources (
                        doc_id, title, issuer, authority_level, doc_type, version,
                        effective_from, effective_to, supersedes, scope_programmes,
                        scope_batches, provenance, retrieved_on, synthetic,
                        file_path, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title = excluded.title,
                        issuer = excluded.issuer,
                        authority_level = excluded.authority_level,
                        doc_type = excluded.doc_type,
                        version = excluded.version,
                        effective_from = excluded.effective_from,
                        effective_to = excluded.effective_to,
                        supersedes = excluded.supersedes,
                        scope_programmes = excluded.scope_programmes,
                        scope_batches = excluded.scope_batches,
                        provenance = excluded.provenance,
                        retrieved_on = excluded.retrieved_on,
                        synthetic = excluded.synthetic,
                        file_path = COALESCE(NULLIF(excluded.file_path, ''), sources.file_path),
                        ingested_at = excluded.ingested_at
                    """,
                    (
                        row["doc_id"].strip(),
                        row["title"].strip(),
                        row["issuer"].strip(),
                        int(row["authority_level"]),
                        row["doc_type"].strip(),
                        row["version"].strip(),
                        row["effective_from"].strip(),
                        (row.get("effective_to") or "").strip(),
                        (row.get("supersedes") or "").strip(),
                        row["scope_programmes"].strip(),
                        row["scope_batches"].strip(),
                        row["provenance"].strip(),
                        row["retrieved_on"].strip(),
                        row["synthetic"].strip().upper(),
                        (row.get("file_path") or "").strip(),
                        now,
                    ),
                )
                count += 1
    return count


def seed_rules_from_csv(csv_path: Path, db_path: Path) -> int:
    """Upsert verified rules into rule_registry and record audit entries in rule_audit_logs."""
    if not csv_path.exists():
        return 0
    count = 0
    now = datetime.now(timezone.utc).isoformat()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return 0
        with db_session(db_path) as conn:
            for row in reader:
                rule_id = (row.get("rule_id") or "").strip()
                if not rule_id:
                    continue
                source_doc_id = row["source_doc_id"].strip()
                src = conn.execute(
                    "SELECT authority_level FROM sources WHERE doc_id = ?",
                    (source_doc_id,),
                ).fetchone()
                if src is None:
                    raise ValueError(
                        f"Rule {rule_id} references unknown source_doc_id '{source_doc_id}'"
                    )
                authority_level = int(src["authority_level"])
                if authority_level == 5:
                    conn.execute(
                        """
                        INSERT INTO rule_audit_logs (
                            timestamp, action, rule_id, source_doc_id, source_section,
                            authority_level, parameter, operator, value,
                            extraction_method, validation_status, notes
                        ) VALUES (?, 'REJECT', ?, ?, ?, ?, ?, ?, ?, 'seed_csv', 'REJECTED', ?)
                        """,
                        (
                            now,
                            rule_id,
                            source_doc_id,
                            row["source_section"].strip(),
                            authority_level,
                            row["parameter"].strip(),
                            row["operator"].strip(),
                            row["value"].strip(),
                            "Authority level 5 (untrusted) cannot write to rule_registry",
                        ),
                    )
                    raise ValueError(
                        f"Rule {rule_id} from authority level 5 source '{source_doc_id}' is forbidden"
                    )

                conn.execute(
                    """
                    INSERT INTO rule_registry (
                        rule_id, description, parameter, operator, value,
                        scope_programmes, scope_batches, effective_from,
                        effective_to, source_doc_id, source_section
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rule_id) DO UPDATE SET
                        description = excluded.description,
                        parameter = excluded.parameter,
                        operator = excluded.operator,
                        value = excluded.value,
                        scope_programmes = excluded.scope_programmes,
                        scope_batches = excluded.scope_batches,
                        effective_from = excluded.effective_from,
                        effective_to = excluded.effective_to,
                        source_doc_id = excluded.source_doc_id,
                        source_section = excluded.source_section
                    """,
                    (
                        rule_id,
                        row["description"].strip(),
                        row["parameter"].strip(),
                        row["operator"].strip(),
                        row["value"].strip(),
                        row["scope_programmes"].strip(),
                        row["scope_batches"].strip(),
                        row["effective_from"].strip(),
                        (row.get("effective_to") or "").strip(),
                        source_doc_id,
                        row["source_section"].strip(),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO rule_audit_logs (
                        timestamp, action, rule_id, source_doc_id, source_section,
                        authority_level, parameter, operator, value,
                        extraction_method, validation_status, notes
                    ) VALUES (?, 'SEED', ?, ?, ?, ?, ?, ?, ?, 'seed_csv', 'VALID', ?)
                    """,
                    (
                        now,
                        rule_id,
                        source_doc_id,
                        row["source_section"].strip(),
                        authority_level,
                        row["parameter"].strip(),
                        row["operator"].strip(),
                        row["value"].strip(),
                        "Seeded from verified source register clause",
                    ),
                )
                count += 1
    return count


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Initialize SQLite schema and optional seed CSVs.")
    parser.add_argument("--db", type=Path, default=settings.sqlite_path, help="SQLite DB path")
    parser.add_argument(
        "--source-register",
        type=Path,
        default=settings.source_register_path,
        help="Optional path to Annex B source_register.csv",
    )
    parser.add_argument(
        "--rules-csv",
        type=Path,
        default=None,
        help="Optional path to Annex C rule_registry.csv seed file",
    )
    args = parser.parse_args()

    db_path = init_db(args.db)
    print(f"Initialized SQLite database at: {db_path}")

    if args.source_register and args.source_register.exists():
        n_sources = seed_sources_from_csv(args.source_register, db_path)
        print(f"Seeded {n_sources} source(s) from {args.source_register}")

    if args.rules_csv and args.rules_csv.exists():
        n_rules = seed_rules_from_csv(args.rules_csv, db_path)
        print(f"Seeded {n_rules} rule(s) from {args.rules_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
