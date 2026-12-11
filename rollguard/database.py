import sqlite3
import json
import datetime
import os


def init_db(db_path='rollguard_audit.db'):
    """Create the SQLite audit database and decisions table if they do not exist."""
    try:
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS decisions
            (case_id TEXT PRIMARY KEY, record_a TEXT, record_b TEXT, decision TEXT, officer TEXT, timestamp TEXT)
        ''')
        conn.commit()
        conn.close()
        return True
    except (sqlite3.Error, OSError):
        return False


def log_decision(case_id, record_a, record_b, decision, officer, db_path='rollguard_audit.db'):
    """Append an officer decision to the audit database. Returns True on success, False on write failure."""
    try:
        if not init_db(db_path):
            return False
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        ts = datetime.datetime.now().isoformat()
        c.execute('''
            INSERT OR REPLACE INTO decisions (case_id, record_a, record_b, decision, officer, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (str(case_id), json.dumps(record_a), json.dumps(record_b), str(decision), str(officer), ts))
        conn.commit()
        conn.close()
        return True
    except (sqlite3.Error, OSError):
        return False


def get_all_decisions(db_path='rollguard_audit.db'):
    """Fetch all decisions from the audit database, initializing it automatically if missing."""
    try:
        if not init_db(db_path):
            return []
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM decisions')
        rows = c.fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except (sqlite3.Error, OSError):
        return []


def get_decision_count(db_path='rollguard_audit.db'):
    """Return total number of logged decisions, initializing the database automatically if missing."""
    try:
        if not init_db(db_path):
            return 0
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM decisions')
        cnt = c.fetchone()[0]
        conn.close()
        return cnt
    except (sqlite3.Error, OSError):
        return 0
