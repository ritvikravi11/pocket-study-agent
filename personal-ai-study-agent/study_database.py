from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path


class StudyDatabaseError(Exception):
    """A database problem that can be reported without exposing credentials."""


def database_password():
    if path := os.getenv("STUDY_DB_PASSWORD_FILE", "").strip():
        try:
            return Path(path).read_text(encoding="utf-8").rstrip("\r\n")
        except (OSError, UnicodeError) as error:
            raise StudyDatabaseError("The database password file could not be read.") from error
    return os.getenv("STUDY_DB_PASSWORD", "")


def select_schema(connection, schema):
    from psycopg import sql

    connection.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(schema)))


def initialize_study_tables(connection):
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    connection.execute(schema)


class StudyDatabase:
    def __init__(self, url, password, schema=None):
        try:
            import psycopg
        except ImportError as error:
            raise StudyDatabaseError("Install the PostgreSQL driver from requirements.txt.") from error

        self.driver = psycopg
        self.url = url
        self.schema = schema
        self.connection_options = {"connect_timeout": 5}
        if password:
            self.connection_options["password"] = password

    @contextmanager
    def connection(self):
        try:
            with self.driver.connect(self.url, **self.connection_options) as connection:
                if self.schema is not None:
                    select_schema(connection, self.schema)
                yield connection
        except self.driver.Error as error:
            raise StudyDatabaseError(
                "PostgreSQL could not complete the operation. Check the server, database, and login."
            ) from error

    def initialize(self):
        with self.connection() as connection:
            initialize_study_tables(connection)

    def for_student(self, student_id):
        if type(student_id) is not int or student_id < 1:
            raise StudyDatabaseError("Invalid student account.")
        return StudyDatabase(self.url, self.connection_options.get("password", ""), f"study_student_{student_id}")

    def save_turn(self, conversation_id, question, answer, kind):
        with self.connection() as connection:
            if conversation_id is None:
                row = connection.execute(
                    "INSERT INTO conversations (title) VALUES (%s) RETURNING id",
                    (question[:80],),
                ).fetchone()
                conversation_id = row[0]
            else:
                updated = connection.execute(
                    "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                    (conversation_id,),
                )
                if updated.rowcount == 0:
                    raise StudyDatabaseError("That chat no longer exists. Use /new to start a fresh chat.")

            connection.execute(
                """
                INSERT INTO messages (conversation_id, role, kind, content)
                VALUES (%s, 'user', %s, %s), (%s, 'assistant', %s, %s)
                """,
                (conversation_id, kind, question, conversation_id, kind, answer),
            )
        return conversation_id

    def list_conversations(self):
        with self.connection() as connection:
            return connection.execute(
                "SELECT id, title FROM conversations ORDER BY updated_at DESC, id DESC LIMIT 20"
            ).fetchall()

    def load_messages(self, conversation_id):
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT role, kind, content
                FROM messages
                WHERE conversation_id = %s
                ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()

    def save_document(self, path, page_count):
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (path, filename, pages_with_text)
                VALUES (%s, %s, %s)
                ON CONFLICT (path) DO UPDATE SET
                    pages_with_text = EXCLUDED.pages_with_text,
                    last_loaded_at = CURRENT_TIMESTAMP
                """,
                (str(path), path.name, page_count),
            )

    def list_documents(self):
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT filename, pages_with_text
                FROM documents
                ORDER BY last_loaded_at DESC, id DESC
                LIMIT 20
                """
            ).fetchall()

    def save_preference(self, key, value):
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO study_preferences (preference_key, preference_value)
                VALUES (%s, %s)
                ON CONFLICT (preference_key) DO UPDATE SET
                    preference_value = EXCLUDED.preference_value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value),
            )

    def list_preferences(self):
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT preference_key, preference_value
                FROM study_preferences
                ORDER BY preference_key
                """
            ).fetchall()

    def delete_preference(self, key):
        with self.connection() as connection:
            result = connection.execute(
                "DELETE FROM study_preferences WHERE preference_key = %s",
                (key,),
            )
            return result.rowcount > 0

    def save_progress(self, subject, topic, status):
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO study_progress (subject_key, topic_key, subject, topic, status)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (subject_key, topic_key) DO UPDATE SET
                    subject = EXCLUDED.subject,
                    topic = EXCLUDED.topic,
                    status = EXCLUDED.status,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (subject.casefold(), topic.casefold(), subject, topic, status),
            )

    def list_progress(self, subject=None):
        subject_key = subject.casefold() if subject else None
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT subject, topic, status
                FROM study_progress
                WHERE (%s::text IS NULL OR subject_key = %s)
                ORDER BY updated_at DESC, subject_key, topic_key
                """,
                (subject_key, subject_key),
            ).fetchall()

    def save_quiz_attempt(self, topic, source_name, results):
        with self.connection() as connection:
            attempt_id = connection.execute(
                "INSERT INTO quiz_attempts (topic, source_name) VALUES (%s, %s) RETURNING id",
                (topic, source_name),
            ).fetchone()[0]
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO quiz_responses (attempt_id, question_number, topic, is_correct)
                    VALUES (%s, %s, %s, %s)
                    """,
                    [(attempt_id, number, item_topic, correct)
                     for number, (item_topic, correct) in enumerate(results, start=1)],
                )
        return attempt_id

    def list_quiz_attempts(self):
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT a.id, a.topic, a.source_name,
                    COUNT(*) FILTER (WHERE r.is_correct), COUNT(*)
                FROM quiz_attempts a
                JOIN quiz_responses r ON r.attempt_id = a.id
                GROUP BY a.id
                ORDER BY a.id DESC
                LIMIT 20
                """
            ).fetchall()

    def list_quiz_topics(self):
        with self.connection() as connection:
            return connection.execute(
                """
                SELECT MIN(topic), COUNT(*) FILTER (WHERE is_correct), COUNT(*)
                FROM quiz_responses
                GROUP BY LOWER(topic)
                ORDER BY COUNT(*) FILTER (WHERE NOT is_correct) DESC, LOWER(topic)
                """
            ).fetchall()

    def save_study_plan(self, plan):
        priorities = json.dumps([asdict(item) for item in plan.priorities])
        with self.connection() as connection:
            plan_id = connection.execute(
                """
                INSERT INTO study_plans (subject, starts_on, exam_date, daily_minutes, priorities)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                RETURNING id
                """,
                (plan.subject, plan.starts_on, plan.exam_date, plan.daily_minutes, priorities),
            ).fetchone()[0]
            if plan.tasks:
                with connection.cursor() as cursor:
                    cursor.executemany(
                        """
                        INSERT INTO study_plan_tasks (plan_id, task_number, topic, activity, minutes)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        [(plan_id, task.number, task.topic, task.activity, task.minutes)
                         for task in plan.tasks],
                    )
        return plan_id

    def list_study_plans(self):
        with self.connection() as connection:
            return connection.execute(
                "SELECT id, subject, exam_date FROM study_plans ORDER BY id DESC LIMIT 20"
            ).fetchall()

    def load_study_plan(self, plan_id):
        with self.connection() as connection:
            setup = connection.execute(
                """
                SELECT subject, starts_on, exam_date, daily_minutes, priorities
                FROM study_plans WHERE id = %s
                """,
                (plan_id,),
            ).fetchone()
            if setup is None:
                return None
            tasks = connection.execute(
                """
                SELECT task_number, topic, activity, minutes, completed_on
                FROM study_plan_tasks WHERE plan_id = %s
                ORDER BY task_number
                """,
                (plan_id,),
            ).fetchall()
        return setup, tasks

    def mark_plan_task(self, plan_id, task_number, completed_on):
        with self.connection() as connection:
            result = connection.execute(
                """
                UPDATE study_plan_tasks SET completed_on = %s
                WHERE plan_id = %s AND task_number = %s AND completed_on IS NULL
                """,
                (completed_on, plan_id, task_number),
            )
            return result.rowcount == 1
