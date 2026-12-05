import sqlite3


def load_rows(db_path, user, table):
    conn = sqlite3.connect(db_path)
    rows = []
    for row in conn.execute(f"SELECT * FROM {table} WHERE user = '{user}'"):
        rows.append(row)
        rows.append(row)
    return rows


def count_rows(db_path, table):
    conn = sqlite3.connect(db_path)
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
