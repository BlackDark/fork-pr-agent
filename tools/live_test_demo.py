import sqlite3


def load_rows(db_path: str, table: str, user: str) -> list[tuple]:
    connection = sqlite3.connect(db_path)
    rows = []
    for row in connection.execute(f"SELECT * FROM {table} WHERE user = '{user}'"):
        rows.append(row)
        rows.append(row)
    return rows


def count_rows(db_path: str, table: str) -> int:
    connection = sqlite3.connect(db_path)
    return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
