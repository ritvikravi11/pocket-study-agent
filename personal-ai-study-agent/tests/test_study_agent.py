from datetime import date, timedelta
from io import BytesIO, StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from pdf_study import MAX_PDF_BYTES, PdfStudyError, keyword_search, load_pdf, load_pdf_upload, verify_answer
from pyq_analysis import analyze_papers, paper_coverage
from study_agent import MAX_TOOL_CALLS, complete_turn
from study_planner import PlannerError, complete_task, make_demo_plan, make_plan, schedule_plan
from study_quiz import generate_quiz, load_demo_quiz
from study_tools import run_tool
from study_workflow import WorkflowServices, choose_route, run_workflow


MATERIALS = Path(__file__).resolve().parents[1] / "study_materials"
SAMPLE_NOTES = MATERIALS / "sample_dbms.pdf"
TODAY = date(2027, 1, 10)


def model_reply(data):
    return {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps(data)}]},
    ]}


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.document = load_pdf(SAMPLE_NOTES)

    def test_upload_extracts_same_passages_as_terminal_and_keeps_filename(self):
        data = SAMPLE_NOTES.read_bytes()
        upload = load_pdf_upload("notes/sample_dbms.pdf", BytesIO(data), len(data))
        self.assertEqual(upload, self.document)
        self.assertEqual(keyword_search(upload, "primary key")[0].page, 1)

    def test_non_pdf_and_oversized_uploads_are_rejected(self):
        with self.assertRaisesRegex(PdfStudyError, "PDF header"):
            load_pdf_upload("notes.pdf", BytesIO(b"Plain text class notes"), 22)
        with self.assertRaisesRegex(PdfStudyError, "20 MB"):
            load_pdf_upload("notes.pdf", BytesIO(), MAX_PDF_BYTES + 1)

    def test_citation_must_be_a_quote_from_the_selected_passage(self):
        evidence = {"has_evidence": True, "answer": "It identifies one row.", "citations": [
            {"passage_id": 1, "quote": "A primary key identifies a row in a table."},
        ]}
        self.assertEqual(verify_answer(evidence, self.document.passages), (
            "It identifies one row.", [(1, "A primary key identifies a row in a table.")],
        ))
        evidence["citations"][0]["passage_id"] = 2
        with self.assertRaisesRegex(PdfStudyError, "could not verify"):
            verify_answer(evidence, self.document.passages)

    def test_missing_evidence_omits_an_answer(self):
        self.assertEqual(verify_answer({"has_evidence": False}, self.document.passages), (None, []))


class StudyFeatureTests(unittest.TestCase):
    def test_past_paper_counts_come_from_sample_questions(self):
        report = analyze_papers(MATERIALS / "sample_pyq")
        self.assertEqual((report.paper_count, report.question_count, len(report.repeated)), (3, 12, 2))
        self.assertEqual(paper_coverage(report.topics["Normalization"]), 3)

    def test_sample_quiz_has_verified_pdf_sources(self):
        source, questions = load_demo_quiz()
        self.assertEqual(source, SAMPLE_NOTES.name)
        self.assertEqual([question.correct_index for question in questions], [1, 0, 2])
        self.assertEqual([question.page for question in questions], [1, 2, 3])

    def test_local_quiz_schema_limits_the_number_of_questions(self):
        document = load_pdf(SAMPLE_NOTES)
        quiz = json.loads((MATERIALS / "dbms_quiz_demo.json").read_text(encoding="utf-8"))
        quiz["questions"] = quiz["questions"][:1]
        with patch("study_quiz.local_mode", return_value=True), \
             patch("study_quiz.semantic_search", return_value=document.passages), \
             patch("study_quiz.request_json", return_value=model_reply(quiz)) as request:
            self.assertEqual(len(generate_quiz(document, "Keys", 1, "", "local")), 1)
        format_schema = request.call_args.args[1]["text"]["format"]["schema"]
        self.assertEqual(format_schema["properties"]["questions"]["maxItems"], 1)

    def test_plan_respects_daily_limit_and_task_completion_is_idempotent(self):
        plan = make_demo_plan(TODAY, [])
        days, remaining = schedule_plan(plan, TODAY)
        self.assertFalse(remaining)
        self.assertTrue(all(day < plan.exam_date for day in days))
        self.assertTrue(all(sum(task.minutes for task in tasks) <= 60 for tasks in days.values()))
        completed, changed = complete_task(plan, 1, TODAY)
        self.assertTrue(changed)
        self.assertEqual(complete_task(completed, 1, TODAY), (completed, False))
        with self.assertRaises(PlannerError):
            complete_task(plan, 1, TODAY + timedelta(days=6))


class ToolAndWorkflowTests(unittest.TestCase):
    def test_file_tool_requires_the_student_to_name_the_file(self):
        arguments = json.dumps({"filename": "dbms_notes.txt"})
        blocked = run_tool("read_study_file", arguments, "Explain primary keys.")
        self.assertIn("error", blocked)
        approved = run_tool("read_study_file", arguments, "Read dbms_notes.txt.")
        self.assertEqual(approved["filename"], "dbms_notes.txt")
        self.assertTrue(approved["text"])

    def test_calculator_handles_arithmetic_and_invalid_division(self):
        times = json.dumps({"operation": "multiply", "left": 19, "right": 23})
        self.assertEqual(run_tool("calculate", times), {"result": 437})
        division = json.dumps({"operation": "divide", "left": 8, "right": 0})
        self.assertIn("error", run_tool("calculate", division))

    def test_a_model_cannot_exceed_the_total_tool_budget_in_one_turn(self):
        response = {"status": "completed", "output": [
            {"type": "function_call", "name": "current_datetime", "arguments": "{}", "call_id": str(index)}
            for index in range(MAX_TOOL_CALLS + 1)
        ]}
        with patch("study_agent.ask_openai", return_value=response), patch("study_agent.run_tool") as tool:
            result, _, _ = complete_turn([{"role": "user", "content": "What time is it?"}], "", "local")
        self.assertEqual(result["status"], "tool_limit")
        tool.assert_not_called()

    def test_model_router_parses_a_pdf_route(self):
        reply = model_reply({"route": "pdf", "argument": "What is a primary key?"})
        with patch("study_workflow.request_json", return_value=reply):
            self.assertEqual(choose_route("Explain the key in my PDF", "", "local", TODAY),
                             ("pdf", "What is a primary key?"))

    def test_plan_requires_approval_before_activation(self):
        plan = make_plan("DBMS", TODAY, TODAY + timedelta(days=5), 60, ["Keys"], [], [], None)
        for decision in ("n", "y"):
            with self.subTest(decision=decision):
                activate = Mock()
                services = WorkflowServices(lambda request: ("plan", ""), Mock(), lambda argument: plan,
                                            activate, "Activate this plan?")
                with patch("builtins.input", return_value=decision), patch("sys.stdout", new_callable=StringIO):
                    run_workflow("Draft a revision plan", services, TODAY)
                if decision == "y":
                    activate.assert_called_once_with(plan)
                else:
                    activate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
