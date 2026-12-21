from datetime import date, timedelta
import os
import unittest
from uuid import uuid4

from study_accounts import AccountError, StudyAccounts
from study_database import StudyDatabase
from study_planner import make_plan


TEST_URL = os.getenv("STUDY_TEST_DATABASE_URL", "")
TEST_PASSWORD = "Fixture only login password"


@unittest.skipUnless(TEST_URL, "Set STUDY_TEST_DATABASE_URL to a disposable PostgreSQL database")
class PostgreSQLAccountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database = StudyDatabase(TEST_URL, os.getenv("STUDY_TEST_DATABASE_PASSWORD", ""))
        cls.accounts = StudyAccounts(cls.database)
        cls.accounts.initialize()

    def username(self):
        return "test_" + uuid4().hex[:18]

    def test_registration_signin_and_password_storage(self):
        name = self.username()
        with self.assertRaises(AccountError):
            self.accounts.register(name, "short")
        account = self.accounts.register(name, TEST_PASSWORD)
        self.assertIsNone(self.accounts.authenticate(name, "Incorrect fixture password"))
        self.assertEqual(self.accounts.authenticate(name.upper(), TEST_PASSWORD), account)
        with self.assertRaises(AccountError):
            self.accounts.register(name, TEST_PASSWORD)
        with self.database.connection() as connection:
            stored, = connection.execute("SELECT password_hash FROM public.study_accounts WHERE id = %s",
                                         (account[0],)).fetchone()
        self.assertTrue(stored.startswith("$argon2id$"))
        self.assertNotIn(TEST_PASSWORD, stored)

    def test_account_temporarily_pauses_login_after_repeated_failures(self):
        name = self.username()
        self.accounts.register(name, TEST_PASSWORD)
        for _ in range(5):
            self.assertIsNone(self.accounts.authenticate(name, "Incorrect fixture password"))
        self.assertIsNone(self.accounts.authenticate(name, TEST_PASSWORD))

    def test_two_accounts_have_separate_chats_quizzes_and_study_plans(self):
        first, _ = self.accounts.register(self.username(), TEST_PASSWORD)
        second, _ = self.accounts.register(self.username(), TEST_PASSWORD)
        alice = self.database.for_student(first)
        bob = self.database.for_student(second)
        conversation = alice.save_turn(None, "What are primary keys?", "Keys identify rows", "chat")
        alice.save_quiz_attempt("Keys", "DBMS notes", [("Keys", True)])
        today = date.today()
        plan = make_plan("DBMS", today, today + timedelta(days=4), 60, ["Keys"], [], [], None)
        plan_id = alice.save_study_plan(plan)
        self.assertTrue(alice.mark_plan_task(plan_id, 1, today))
        self.assertEqual(alice.load_study_plan(plan_id)[1][0][-1], today)
        self.assertEqual(len(alice.load_messages(conversation)), 2)
        self.assertEqual(alice.list_quiz_topics(), [("Keys", 1, 1)])
        self.assertEqual(bob.load_messages(conversation), [])
        self.assertEqual(bob.list_quiz_topics(), [])
        self.assertIsNone(bob.load_study_plan(plan_id))


if __name__ == "__main__":
    unittest.main()
