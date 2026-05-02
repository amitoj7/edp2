"""Command-line query tool for ANPR SQLite detections."""

import argparse
import csv
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, List, Sequence, Tuple

from config import get_config
from utils import ensure_dir


def parse_args() -> argparse.Namespace:
    """Parse database query arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Query ANPR detections database")
    parser.add_argument("--all", action="store_true", help="Print all records")
    parser.add_argument("--today", action="store_true", help="Print today's detections")
    parser.add_argument("--plate", type=str, default="", help="Search by plate text")
    parser.add_argument("--export", type=Path, default=None, help="Export filtered results to CSV")
    parser.add_argument("--stats", action="store_true", help="Print aggregate statistics")
    return parser.parse_args()


def connect_db(database_path: Path) -> sqlite3.Connection:
    """Connect to the SQLite database.

    Args:
        database_path: Database file path.

    Returns:
        sqlite3.Connection: SQLite connection.
    """
    if not database_path.exists():
        raise FileNotFoundError("Database not found: %s" % database_path)
    return sqlite3.connect(str(database_path))


def build_query(args: argparse.Namespace) -> Tuple[str, List[Any]]:
    """Build a filtered SQL query from CLI arguments.

    Args:
        args: Parsed arguments.

    Returns:
        Tuple[str, List[Any]]: SQL query and parameters.
    """
    clauses: List[str] = []
    params: List[Any] = []
    if args.today:
        clauses.append("timestamp LIKE ?")
        params.append("%s%%" % date.today().isoformat())
    if args.plate:
        clauses.append("plate_text LIKE ?")
        params.append("%%%s%%" % args.plate.upper())
    query = "SELECT id, plate_text, confidence, timestamp, image_path, model_used, fps FROM detections"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY timestamp DESC"
    return query, params


def fetch_rows(connection: sqlite3.Connection, query: str, params: Sequence[Any]) -> List[Tuple[Any, ...]]:
    """Fetch detection rows from SQLite.

    Args:
        connection: SQLite connection.
        query: SQL query.
        params: Query parameters.

    Returns:
        List[Tuple[Any, ...]]: Result rows.
    """
    cursor = connection.execute(query, tuple(params))
    return cursor.fetchall()


def print_rows(rows: List[Tuple[Any, ...]]) -> None:
    """Print detection rows to the terminal.

    Args:
        rows: Rows returned by fetch_rows.
    """
    for row in rows:
        print("%s | %s | %.3f | %s | %s | %s | %.2f" % row)
    print("Rows: %d" % len(rows))


def export_rows(output_path: Path, rows: List[Tuple[Any, ...]]) -> None:
    """Export rows to a CSV file.

    Args:
        output_path: CSV output path.
        rows: Rows to export.
    """
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "plate_text", "confidence", "timestamp", "image_path", "model_used", "fps"])
        writer.writerows(rows)


def print_stats(connection: sqlite3.Connection) -> None:
    """Print aggregate detection statistics.

    Args:
        connection: SQLite connection.
    """
    total = connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    unique = connection.execute("SELECT COUNT(DISTINCT plate_text) FROM detections").fetchone()[0]
    print("Total plates: %d" % total)
    print("Unique plates: %d" % unique)
    print("Detections per hour:")
    for hour, count in connection.execute(
        "SELECT substr(timestamp, 1, 13) AS hour, COUNT(*) FROM detections GROUP BY hour ORDER BY hour DESC"
    ).fetchall():
        print("%s: %d" % (hour, count))
    print("Top 10 plates:")
    for plate, count in connection.execute(
        "SELECT plate_text, COUNT(*) FROM detections GROUP BY plate_text ORDER BY COUNT(*) DESC LIMIT 10"
    ).fetchall():
        print("%s: %d" % (plate, count))


def main() -> None:
    """Run the query CLI."""
    args = parse_args()
    config = get_config()
    connection = connect_db(config.storage.database_path)
    try:
        if args.stats:
            print_stats(connection)
        if args.all or args.today or args.plate or args.export:
            query, params = build_query(args)
            rows = fetch_rows(connection, query, params)
            print_rows(rows)
            if args.export is not None:
                output_path = args.export if args.export.is_absolute() else config.project_root / args.export
                export_rows(output_path, rows)
                print("Exported to %s" % output_path)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
