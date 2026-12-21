import re

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from psycopg import sql

from study_database import initialize_study_tables, select_schema


class AccountError(Exception):
    """A sign-in or registration input the student can correct."""


class StudyAccounts:
    def __init__(self, database):
        self.database = database
        self.hasher = PasswordHasher()
        self.dummy_hash = self.hasher.hash("Unused password for a missing account")

    def initialize(self):
        with self.database.connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS public.study_accounts (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TIMESTAMPTZ
                )
            """)

    def register(self, username, password):
        name = username.strip().casefold()
        if re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,31}", name) is None:
            raise AccountError("Use 3 to 32 letters, numbers, underscores, or hyphens. Start with a letter or number.")
        if not 12 <= len(password) <= 128:
            raise AccountError("Use a password of 12 to 128 characters.")
        password_hash = self.hasher.hash(password)
        with self.database.connection() as connection:
            record = connection.execute("""
                INSERT INTO public.study_accounts (username, password_hash)
                VALUES (%s, %s) ON CONFLICT (username) DO NOTHING RETURNING id
            """, (name, password_hash)).fetchone()
            if record is None:
                raise AccountError("This username is unavailable. Choose another one.")
            student_id = record[0]
            schema = self.database.for_student(student_id).schema
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            select_schema(connection, schema)
            initialize_study_tables(connection)
        return student_id, name

    def authenticate(self, username, password):
        name = username.strip().casefold()
        if len(name) > 32 or len(password) > 128:
            return None
        with self.database.connection() as connection:
            record = connection.execute("""
                SELECT id, password_hash, COALESCE(locked_until > CURRENT_TIMESTAMP, false)
                FROM public.study_accounts WHERE username = %s FOR UPDATE
            """, (name,)).fetchone()
            if record is None:
                self.matches(self.dummy_hash, password)
                return None
            student_id, password_hash, locked = record
            if locked:
                return None
            if not self.matches(password_hash, password):
                connection.execute("""
                    UPDATE public.study_accounts
                    SET failed_attempts = CASE WHEN failed_attempts >= 4 THEN 0 ELSE failed_attempts + 1 END,
                        locked_until = CASE WHEN failed_attempts >= 4 THEN CURRENT_TIMESTAMP + INTERVAL '30 seconds' END
                    WHERE id = %s
                """, (student_id,))
                return None
            if self.hasher.check_needs_rehash(password_hash):
                password_hash = self.hasher.hash(password)
            connection.execute("""
                UPDATE public.study_accounts SET failed_attempts = 0, locked_until = NULL, password_hash = %s
                WHERE id = %s
            """, (password_hash, student_id))
        return student_id, name

    def matches(self, password_hash, password):
        try:
            return self.hasher.verify(password_hash, password)
        except (InvalidHashError, VerificationError):
            return False
