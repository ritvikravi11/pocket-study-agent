from dataclasses import dataclass, field, replace
from datetime import date, timedelta
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.error import URLError
from uuid import uuid4

import streamlit as st

from groq_api import GroqError, groq_configured, groq_mode, groq_model
from local_model import CHAT_MODEL, LocalModelError, hybrid_mode, local_mode
from openai_api import get_answer_text
from pdf_study import PdfStudyError, answer_from_pdf, load_pdf, load_pdf_upload
from pyq_analysis import analyze_papers, paper_coverage
from study_agent import StudySession, complete_turn
from study_database import StudyDatabase, StudyDatabaseError, database_password
from study_memory import recall_study_memory
from study_planner import (
    PlannerError, StudyPlan, complete_task, make_requested_plan, quiz_totals, read_saved_plan, schedule_plan,
)
from study_quiz import QuizQuestion, generate_quiz, load_demo_quiz


MATERIALS = Path(__file__).with_name("study_materials")
LOCAL_START = "Start the local models with `python run_local.py --web`."


@dataclass
class Message:
    role: str
    text: str
    filename: str = ""
    citations: list[tuple[int, str]] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)


@dataclass
class Quiz:
    topic: str
    source: str
    questions: list[QuizQuestion]
    key: str = field(default_factory=lambda: uuid4().hex)
    answers: list[int] | None = None


@dataclass
class Workspace:
    study: StudySession = field(default_factory=StudySession)
    messages: list[Message] = field(default_factory=list)
    quiz: Quiz | None = None
    attempts: list[tuple[str, str, int, int]] = field(default_factory=list)
    draft: StudyPlan | None = None


@st.cache_resource
def connect_database(url, password):
    database = StudyDatabase(url, password)
    database.initialize()
    return database


@st.cache_resource
def connect_accounts(url, password):
    from study_accounts import StudyAccounts

    accounts = StudyAccounts(StudyDatabase(url, password))
    accounts.initialize()
    return accounts


def render_sign_in(accounts):
    from study_accounts import AccountError

    st.title("Personal AI Study Agent")
    signin, register = st.tabs(("Sign in", "Create account"))
    for panel, label, create in ((signin, "Sign in", False), (register, "Create account", True)):
        with panel, st.form(f"account_{create}"):
            username = st.text_input("Username", max_chars=32)
            password = st.text_input("Password", type="password", max_chars=128,
                                     help="Use at least 12 characters." if create else None)
            submit = st.form_submit_button(label, type="primary")
        if submit:
            try:
                student = accounts.register(username, password) if create else accounts.authenticate(username, password)
            except (AccountError, StudyDatabaseError) as error:
                panel.error(str(error))
                continue
            if student is None:
                panel.error("Sign-in failed. Check your details or wait briefly and try again.")
                continue
            st.session_state.clear()
            st.session_state.student = student
            st.rerun()


def render_sidebar(workspace, database):
    study = workspace.study
    with st.sidebar:
        st.title("Study Agent")
        provider = "Groq cloud" if groq_mode() else "Local AI"
        if hybrid_mode():
            provider = "Groq answers · Local PDF search"
        storage = "PostgreSQL connected" if database else "Browser session"
        st.caption(f"{provider} · {storage}")
        if student := st.session_state.get("student"):
            st.text(student[1])
            if st.button("Sign out", width="stretch"):
                st.session_state.clear()
                st.rerun()
        page = st.radio("Workspace", ("Tutor", "Quiz", "Past papers", "Study plan", "Progress"))
        st.divider()
        st.subheader("Study notes")
        upload = st.file_uploader("Upload PDF notes", type="pdf", help="Use a text-based PDF up to 20 MB.")
        try:
            if upload is not None and st.button("Use uploaded PDF", width="stretch"):
                study.document = load_pdf_upload(upload.name, upload, upload.size)
                st.session_state.tutor_mode = "Ask my PDF"
            if st.button("Load sample DBMS notes", width="stretch"):
                study.document = load_pdf(MATERIALS / "sample_dbms.pdf")
                st.session_state.tutor_mode = "Ask my PDF"
        except PdfStudyError as error:
            st.error(str(error))
        if study.document:
            st.caption("Active notes")
            st.text(study.document.filename)
            st.caption(f"{len({item.page for item in study.document.passages})} pages with text")
    return page


def render_message(message):
    with st.chat_message(message.role):
        st.text(message.text)
        for tool in message.tools:
            st.caption(tool)
        if message.citations:
            with st.expander("View PDF sources", expanded=True):
                for page, quote in message.citations:
                    st.text(f"{message.filename}, page {page}\n{quote}")


def answer_question(study, question, mode, database):
    if mode == "Ask my PDF":
        if study.document is None:
            raise PdfStudyError("Load a PDF in the sidebar first.")
        text, citations = answer_from_pdf(study.document, question, "", groq_model() if groq_mode() else CHAT_MODEL)
        if text is None:
            return Message("assistant", "I could not find enough evidence in the PDF to answer that question."), None
        reply = Message("assistant", text, study.document.filename, citations)
        saved_text = "\n\n".join([text] + [f"{reply.filename}, page {page}\n{quote}" for page, quote in citations])
        return reply, ("pdf", saved_text)

    history = study.history + [{"role": "user", "content": question}]
    tools = []
    context = recall_study_memory(database, question)
    model = groq_model() if groq_mode() else CHAT_MODEL
    response, _, _ = complete_turn(history, "", model, context, report_tool=tools.append)
    text = get_answer_text(response)
    if response.get("status") != "completed":
        raise LocalModelError("The model could not finish this answer. Try a shorter question.")
    if not text:
        raise LocalModelError("The model returned no answer. Try rephrasing your question.")
    study.history = history
    return Message("assistant", text, tools=tools), ("chat", text)


def render_tutor(workspace, database):
    study = workspace.study
    st.header("Study chat")
    col_mode, col_new = st.columns([3, 1], vertical_alignment="bottom")
    with col_mode:
        mode = st.radio("Answer with", ("General tutor", "Ask my PDF"), horizontal=True, key="tutor_mode")
    with col_new:
        if st.button("New chat", disabled=not workspace.messages, width="stretch"):
            study.history = []
            study.conversation_id = None
            workspace.messages.clear()
            st.rerun()
    if not workspace.messages:
        st.info("Ask a study question, or load a PDF to get an answer with page references.")
    for message in workspace.messages:
        render_message(message)
    cloud = groq_mode()
    ready = local_mode() or (cloud and groq_configured())
    question = st.chat_input("Ask a study question", max_chars=2000, disabled=not ready)
    if cloud and not groq_configured():
        st.warning("Set GROQ_API_KEY in the server environment to use Groq.")
    elif not (local_mode() or cloud):
        st.warning(LOCAL_START)
    if question and question.strip():
        question = question.strip()
        user_message = Message("user", question)
        render_message(user_message)
        with st.spinner("Looking up your question…"):
            reply, record = answer_question(study, question, mode, database)
        workspace.messages.extend((user_message, reply))
        render_message(reply)
        if database and record:
            kind, text = record
            study.conversation_id = database.save_turn(study.conversation_id, question, text, kind)
        st.rerun()


def render_quiz(workspace, database):
    st.header("Quiz practice")
    study = workspace.study
    if study.document is None:
        st.info("Load a PDF to generate a quiz, or try the sample quiz below.")
    ready = local_mode() or (groq_mode() and groq_configured())
    with st.form("make_quiz"):
        topic_col, count_col = st.columns([3, 1])
        topic = topic_col.text_input("Topic from your PDF", max_chars=80, placeholder="Primary keys")
        count = count_col.number_input("Questions", min_value=1, max_value=5, value=1)
        generate = st.form_submit_button("Generate quiz", type="primary", disabled=not (study.document and ready))
    if generate:
        topic = topic.strip()
        if topic:
            with st.spinner("Writing questions from your notes…"):
                questions = generate_quiz(study.document, topic, count, "", groq_model() if groq_mode() else CHAT_MODEL)
            workspace.quiz = Quiz(topic, study.document.filename, questions)
        else:
            st.warning("Enter a topic from your PDF.")
    if st.button("Try sample quiz"):
        source, questions = load_demo_quiz()
        workspace.quiz = Quiz("DBMS practice", source, questions)
    quiz = workspace.quiz
    if quiz is None:
        return
    st.subheader(quiz.topic)
    st.text(f"Source · {quiz.source}")

    if quiz.answers is None:
        with st.form(f"answer_{quiz.key}"):
            answers = [
                st.radio(f"{number}. {question.prompt}", range(len(question.options)),
                         format_func=question.options.__getitem__, index=None, key=f"{quiz.key}_{number}")
                for number, question in enumerate(quiz.questions, start=1)
            ]
            submit = st.form_submit_button("Check answers", type="primary")
        if submit:
            if any(answer is None for answer in answers):
                st.warning("Choose an answer for each question.")
                return
            quiz.answers = answers
            results = [(question.topic, answer == question.correct_index)
                       for question, answer in zip(quiz.questions, answers, strict=True)]
            study.quiz_results.extend(results)
            workspace.attempts.append((quiz.topic, quiz.source, sum(passed for _, passed in results), len(results)))
            if database:
                database.save_quiz_attempt(quiz.topic, quiz.source, results)
            st.rerun()
        return

    score = sum(answer == question.correct_index for question, answer in zip(quiz.questions, quiz.answers, strict=True))
    st.metric("Score", f"{score} / {len(quiz.questions)}")
    for question, answer in zip(quiz.questions, quiz.answers, strict=True):
        with st.container(border=True):
            st.text(question.prompt)
            if answer == question.correct_index:
                st.success("Correct")
            else:
                st.warning(f"Correct answer · {question.options[question.correct_index]}")
            st.text(question.explanation)
            st.text(f"{quiz.source}, page {question.page}\n{question.quote}")


def analyze_uploads(papers, topic_map):
    if len(papers) > 10 or sum(paper.size for paper in papers) > 40 * 1024**2:
        raise PdfStudyError("Choose up to 10 papers with a combined size of at most 40 MB.")
    if topic_map is not None and topic_map.size > 64 * 1024:
        raise PdfStudyError("Choose a topics.json file up to 64 KB.")
    with TemporaryDirectory(prefix="study-papers-") as folder:
        directory = Path(folder)
        for number, paper in enumerate(papers, start=1):
            name = re.sub(r"[^\w. -]", "_", Path(paper.name).stem)[:100]
            (directory / f"{number}-{name}.pdf").write_bytes(paper.getbuffer())
        if topic_map is not None:
            (directory / "topics.json").write_bytes(topic_map.getbuffer())
        return analyze_papers(directory)


def render_papers(workspace):
    st.header("Past papers")
    uploads = st.file_uploader("Upload question papers", type="pdf", accept_multiple_files=True)
    topic_map = st.file_uploader("Topic keywords (optional topics.json)", type="json")
    first, second = st.columns(2)
    if first.button("Analyze uploaded papers", type="primary", disabled=not uploads):
        workspace.study.pyq_report = analyze_uploads(uploads, topic_map)
    if second.button("Analyze sample DBMS papers"):
        workspace.study.pyq_report = analyze_papers(MATERIALS / "sample_pyq")
    report = workspace.study.pyq_report
    if report is None:
        return

    metrics = st.columns(3)
    metrics[0].metric("Papers analyzed", report.paper_count)
    metrics[1].metric("Questions found", report.question_count)
    metrics[2].metric("Repeated groups", len(report.repeated))
    if report.topics:
        st.subheader("Topic frequency")
        st.dataframe([{"Topic": name, "Papers": f"{paper_coverage(questions)} / {report.paper_count}",
                       "Questions": len(questions)} for name, questions in report.topics.items()], hide_index=True)
        topic = st.selectbox("Show questions for", list(report.topics))
        for question in report.topics[topic]:
            st.text(f"{question.source}\n{question.text}")
    if report.repeated:
        with st.expander("Repeated questions"):
            for group in report.repeated:
                st.text("\n".join([group[0].text] + [question.source for question in group]))
    if report.review:
        with st.expander(f"Unclassified questions ({len(report.review)})"):
            for question, _ in report.review:
                st.text(f"{question.source}\n{question.text}")
    for warning in report.warnings:
        st.warning(warning)


def render_plan_schedule(plan, today):
    st.text(f"{plan.subject} · Exam {plan.exam_date:%d %b %Y} · {plan.daily_minutes} minutes per day")
    schedule, waiting = schedule_plan(plan, today)
    if schedule:
        st.dataframe([{"Date": day, "Task": f"{task.activity} {task.topic}", "Minutes": task.minutes}
                      for day, tasks in schedule.items() for task in tasks], hide_index=True)
    if waiting:
        st.warning(f"{len(waiting)} tasks do not fit before the exam. Increase daily time or reduce topics.")
    finished = sum(task.completed_on is not None for task in plan.tasks)
    if plan.tasks:
        st.progress(finished / len(plan.tasks), text=f"{finished} of {len(plan.tasks)} tasks completed")
    else:
        st.info("All topics in this plan are already marked completed.")


def render_planner(workspace, database):
    st.header("Study plan")
    study = workspace.study
    today = date.today()
    with st.form("plan_request"):
        subject = st.text_input("Subject", max_chars=80, placeholder="DBMS")
        exam_col, minutes_col = st.columns(2)
        exam = exam_col.date_input("Exam date", today + timedelta(days=5), min_value=today + timedelta(days=1))
        minutes = minutes_col.number_input("Minutes per day", min_value=1, max_value=1440, value=60)
        topics = st.text_area("Topics, separated by commas", max_chars=1000, placeholder="Keys, Normalization, Transactions")
        use_papers = st.checkbox("Include topics from the current past-paper analysis",
                                 disabled=not (study.pyq_report and study.pyq_report.topics))
        draft = st.form_submit_button("Draft plan", type="primary")
    if draft:
        topics = ", ".join(part for part in (topics.strip(), "@pyq" if use_papers else "") if part)
        workspace.draft = make_requested_plan(
            f"{subject} | {exam.isoformat()} | {minutes} | {topics}", today, database, study.pyq_report, study.quiz_results,
        )

    if workspace.draft:
        st.subheader("Review draft")
        render_plan_schedule(workspace.draft, today)
        approve, discard = st.columns(2)
        if approve.button("Activate plan", type="primary"):
            plan = workspace.draft
            if database:
                plan = replace(plan, plan_id=database.save_study_plan(plan))
            study.plan = plan
            workspace.draft = None
            st.rerun()
        if discard.button("Discard draft"):
            workspace.draft = None
            st.rerun()

    if database:
        saved = {plan_id: f"{subject} · {exam:%d %b %Y}" for plan_id, subject, exam in database.list_study_plans()}
        if saved:
            selected = st.selectbox("Saved plans", list(saved), format_func=saved.__getitem__)
            if st.button("Open saved plan"):
                study.plan = read_saved_plan(database, selected)
    if study.plan is None:
        return
    st.subheader("Active plan")
    render_plan_schedule(study.plan, today)
    outstanding = {task.number: f"{task.activity} {task.topic}" for task in study.plan.tasks if task.completed_on is None}
    if outstanding and study.plan.starts_on <= today < study.plan.exam_date:
        with st.form("complete_task"):
            number = st.selectbox("Task finished", list(outstanding), format_func=outstanding.__getitem__)
            mark = st.form_submit_button("Mark complete")
        if mark:
            plan, changed = complete_task(study.plan, number, today)
            if changed and database and plan.plan_id is not None:
                database.mark_plan_task(plan.plan_id, number, today)
                plan = read_saved_plan(database, plan.plan_id)
            study.plan = plan
            st.rerun()


def render_progress(workspace, database):
    st.header("Progress")
    plan = workspace.study.plan
    plan_label = "Active plan"
    if database:
        if plan and plan.plan_id is not None:
            plan = read_saved_plan(database, plan.plan_id)
        elif plan is None and (saved := database.list_study_plans()):
            plan = read_saved_plan(database, saved[0][0])
            plan_label = "Latest saved plan"
    attempts = [tuple(row[1:]) for row in database.list_quiz_attempts()] if database else workspace.attempts
    topics = database.list_quiz_topics() if database else quiz_totals(workspace.study.quiz_results)
    tasks = plan.tasks if plan else ()
    correct, answered = sum(row[1] for row in topics), sum(row[2] for row in topics)
    if plan:
        st.text(f"{plan_label} · {plan.subject}")
    metrics = st.columns(3)
    metrics[0].metric("Tasks completed", f"{sum(task.completed_on is not None for task in tasks)} / {len(tasks)}")
    metrics[1].metric("Quiz attempts shown", len(attempts))
    metrics[2].metric("Quiz accuracy", f"{correct / answered:.0%}" if answered else "—")
    if topics:
        st.subheader("Quiz performance by topic")
        st.dataframe([{"Topic": topic, "Correct": hit, "Answered": total,
                       "Review": "Yes" if hit < total else ""} for topic, hit, total in topics], hide_index=True)
    if attempts:
        st.subheader("Recent attempts")
        st.dataframe([{"Topic": topic, "Source": source, "Score": f"{hit} / {total}"}
                      for topic, source, hit, total in attempts], hide_index=True)
    if database and (progress := database.list_progress()):
        st.subheader("Tracked topics")
        st.dataframe([{"Subject": subject, "Topic": topic, "Status": status}
                      for subject, topic, status in progress], hide_index=True)
    if not (tasks or attempts):
        st.info("Finish a quiz or activate a study plan to see your progress here.")


def main():
    st.set_page_config(page_title="Personal AI Study Agent", layout="wide", initial_sidebar_state="expanded")
    url = os.getenv("STUDY_DATABASE_URL", "").strip()
    database = None
    if os.getenv("STUDY_REQUIRE_LOGIN") == "1":
        if not url:
            st.error("Sign-in mode needs a PostgreSQL connection. Set STUDY_DATABASE_URL before starting the app.")
            return
        try:
            accounts = connect_accounts(url, database_password())
        except StudyDatabaseError as error:
            st.error(str(error))
            return
        if (student := st.session_state.get("student")) is None:
            render_sign_in(accounts)
            return
        database = accounts.database.for_student(student[0])
    elif url:
        try:
            database = connect_database(url, database_password())
        except StudyDatabaseError as error:
            st.warning(f"Using the browser session for storage. {error}")
    if "workspace" not in st.session_state:
        st.session_state.workspace = Workspace()
    workspace = st.session_state.workspace
    try:
        page = render_sidebar(workspace, database)
        if page == "Past papers":
            render_papers(workspace)
        else:
            views = {"Tutor": render_tutor, "Quiz": render_quiz, "Study plan": render_planner, "Progress": render_progress}
            views[page](workspace, database)
    except (PdfStudyError, PlannerError, StudyDatabaseError, LocalModelError, GroqError) as error:
        st.error(str(error))
    except (URLError, TimeoutError):
        st.error("The local models could not complete this request. Check the launcher window and try a shorter request.")
    except (OSError, ValueError):
        st.error("The item could not be read. Check the file or form and try again.")


main()
