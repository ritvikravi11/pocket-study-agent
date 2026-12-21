from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

from pyq_analysis import analyze_papers, paper_coverage
from study_database import StudyDatabaseError
from study_memory import clean_label


PLAN_COMMANDS = {"/plan", "/plan-demo", "/plan-show", "/plan-done", "/plans", "/plan-open"}
STATUS_WEIGHT = {"weak": 4, "pending": 2, "revising": 1, "untracked": 0}
STUDY_BLOCK_MINUTES = 30


class PlannerError(Exception):
    """A plan input or command the student can correct."""


@dataclass(frozen=True)
class Priority:
    topic: str
    status: str
    papers_hit: int = 0
    papers_total: int = 0
    quiz_correct: int = 0
    quiz_total: int = 0

    @property
    def paper_share(self):
        return self.papers_hit / self.papers_total if self.papers_total else 0

    @property
    def miss_share(self):
        return (self.quiz_total - self.quiz_correct) / self.quiz_total if self.quiz_total else 0

    @property
    def score(self):
        return STATUS_WEIGHT[self.status] + 3 * self.paper_share + 3 * self.miss_share


@dataclass(frozen=True)
class PlanTask:
    number: int
    topic: str
    activity: str
    minutes: int
    completed_on: date | None = None


@dataclass(frozen=True)
class StudyPlan:
    subject: str
    starts_on: date
    exam_date: date
    daily_minutes: int
    priorities: tuple[Priority, ...]
    tasks: tuple[PlanTask, ...]
    plan_id: int | None = None


def parse_plan_request(argument, today):
    parts = [clean_label(part) for part in argument.split("|")]
    if not 3 <= len(parts) <= 4 or not parts[0] or len(parts[0]) > 80:
        raise PlannerError("Use /plan SUBJECT | YYYY-MM-DD | MINUTES_PER_DAY | TOPIC1, TOPIC2.")
    subject, exam, minutes = parts[:3]
    try:
        exam_date = date.fromisoformat(exam)
    except ValueError:
        raise PlannerError("Enter the exam date as YYYY-MM-DD.") from None
    if exam_date.isoformat() != exam:
        raise PlannerError("Enter the exam date as YYYY-MM-DD.")
    if exam_date <= today:
        raise PlannerError("Choose a future exam date. Study blocks are scheduled before exam day.")
    try:
        daily_minutes = int(minutes)
    except ValueError:
        raise PlannerError("Enter daily study minutes as a whole number from 1 to 1440.") from None
    if not 1 <= daily_minutes <= 1440:
        raise PlannerError("Enter daily study minutes as a whole number from 1 to 1440.")

    topics = [clean_label(topic) for topic in parts[3].split(",")] if len(parts) == 4 and parts[3] else []
    if any(not topic or len(topic) > 80 for topic in topics):
        raise PlannerError("Use comma-separated topics with up to 80 characters per topic.")
    return subject, exam_date, daily_minutes, topics


def quiz_totals(results):
    totals = Counter()
    correct = Counter()
    for topic, passed in results:
        key = clean_label(topic).casefold()
        totals[key] += 1
        correct[key] += int(passed)
    return [(topic, correct[topic], total) for topic, total in totals.items()]


def rank_topics(topic_names, progress, quiz_scores, pyq_report):
    statuses = {clean_label(topic).casefold(): status for _, topic, status in progress}
    totals = {clean_label(topic).casefold(): (correct, total) for topic, correct, total in quiz_scores}
    coverage = {}
    if pyq_report is not None:
        coverage = {
            clean_label(topic).casefold(): (paper_coverage(questions), pyq_report.paper_count)
            for topic, questions in pyq_report.topics.items()
        }

    seen = set()
    priorities = []
    for topic in topic_names:
        key = topic.casefold()
        status = statuses.get(key, "untracked")
        if key in seen or status == "completed":
            continue
        seen.add(key)
        priorities.append(Priority(topic, status, *coverage.get(key, (0, 0)), *totals.get(key, (0, 0))))
    return tuple(sorted(priorities, key=lambda item: item.score, reverse=True))


def make_plan(subject, today, exam_date, daily_minutes, topics, progress, quiz_scores, pyq_report):
    if not topics:
        raise PlannerError("Add syllabus topics to /plan, or use @pyq after analyzing your papers.")
    priorities = rank_topics(topics, progress, quiz_scores, pyq_report)
    block = min(daily_minutes, STUDY_BLOCK_MINUTES)
    tasks = []
    for priority in priorities:
        tasks.append(PlanTask(len(tasks) + 1, priority.topic, "Review", block))
    for priority in priorities:
        if priority.status == "weak" or priority.miss_share > 0 or priority.paper_share >= 0.5:
            tasks.append(PlanTask(len(tasks) + 1, priority.topic, "Practice", block))
    if tasks:
        tasks.append(PlanTask(len(tasks) + 1, "all reviewed topics", "Recall", block))
    return StudyPlan(subject, today, exam_date, daily_minutes, priorities, tuple(tasks))


def schedule_plan(plan, today):
    completed_minutes = Counter()
    for task in plan.tasks:
        if task.completed_on:
            completed_minutes[task.completed_on] += task.minutes

    day = max(today, plan.starts_on)
    used_minutes = completed_minutes.copy()
    scheduled = {}
    waiting = []
    for task in plan.tasks:
        if task.completed_on is not None:
            continue
        if task.activity == "Recall":
            day = max(day, plan.exam_date - timedelta(days=1))
        while day < plan.exam_date and used_minutes[day] + task.minutes > plan.daily_minutes:
            day += timedelta(days=1)
        if day >= plan.exam_date:
            waiting.append(task)
            continue
        scheduled.setdefault(day, []).append(task)
        used_minutes[day] += task.minutes
    return scheduled, waiting


def complete_task(plan, number, today):
    if not plan.starts_on <= today < plan.exam_date:
        raise PlannerError("Task completion is available from the plan start through the day before the exam.")
    for task in plan.tasks:
        if task.number == number:
            if task.completed_on is not None:
                return plan, False
            tasks = tuple(replace(item, completed_on=today) if item.number == number else item for item in plan.tasks)
            return replace(plan, tasks=tasks), True
    raise PlannerError("That task number does not exist. Use /plan-show to see task numbers.")


def print_plan(plan, today):
    label = f" #{plan.plan_id}" if plan.plan_id is not None else ""
    print(f"\nStudy plan{label} for {plan.subject}. Exam {plan.exam_date}. Up to {plan.daily_minutes} minutes a day.")
    if plan.priorities:
        print("\nRevision priorities")
        for item in plan.priorities:
            reasons = [item.status]
            if item.papers_total:
                reasons.append(f"PYQ coverage {item.papers_hit}/{item.papers_total}")
            if item.quiz_total:
                reasons.append(f"quiz {item.quiz_correct}/{item.quiz_total} correct")
            print(f"- {item.topic} | {' | '.join(reasons)}")

    scheduled, waiting = schedule_plan(plan, today)
    finished = [task for task in plan.tasks if task.completed_on is not None]
    print(f"\nCompleted tasks: {len(finished)}/{len(plan.tasks)}.")
    if finished:
        print("Done: " + ", ".join(f"#{task.number} {task.topic}" for task in finished))
    if not plan.tasks:
        print("Every topic in this plan is already marked completed.")
    for day, tasks in scheduled.items():
        minutes = sum(task.minutes for task in tasks)
        print(f"\n{day} | {minutes} minutes scheduled")
        for task in tasks:
            print(f"  #{task.number} {task.activity} {task.topic} ({task.minutes} minutes)")
    if waiting:
        print("\nOut of time before the exam for:")
        for task in waiting:
            print(f"  #{task.number} {task.activity} {task.topic} ({task.minutes} minutes)")
    if scheduled:
        print("Use /plan-done NUMBER after finishing a task.")


def read_saved_plan(database, plan_id):
    record = database.load_study_plan(plan_id)
    if record is None:
        raise PlannerError("Saved plan not found. Use /plans to see available IDs.")
    setup, tasks = record
    subject, starts_on, exam_date, daily_minutes, priorities = setup
    return StudyPlan(
        subject, starts_on, exam_date, daily_minutes,
        tuple(Priority(**priority) for priority in priorities),
        tuple(PlanTask(*task) for task in tasks),
        plan_id,
    )


def positive_number(value, description):
    try:
        number = int(value)
    except ValueError:
        raise PlannerError(f"Enter a valid {description}.") from None
    if not 0 < number <= 2**63 - 1:
        raise PlannerError(f"Enter a valid {description}.")
    return number


def make_demo_plan(today, quiz_results):
    demo_folder = Path(__file__).with_name("study_materials") / "sample_pyq"
    report = analyze_papers(demo_folder)
    return make_plan(
        "DBMS demo", today, today + timedelta(days=5), 60,
        list(report.topics), [], quiz_totals(quiz_results), report,
    )


def make_requested_plan(argument, today, database, pyq_report, quiz_results):
    subject, exam_date, minutes, topics = parse_plan_request(argument, today)
    progress = database.list_progress(subject) if database is not None else []
    scores = database.list_quiz_topics() if database is not None else quiz_totals(quiz_results)
    report = None
    if any(topic.casefold() == "@pyq" for topic in topics):
        if pyq_report is None or not pyq_report.topics:
            raise PlannerError("Run /pyq on this subject's papers with a topic map before using @pyq.")
        report = pyq_report
        topics = [topic for topic in topics if topic.casefold() != "@pyq"] + list(report.topics)
    if not topics:
        topics = [topic for _, topic, _ in progress]
    return make_plan(subject, today, exam_date, minutes, topics, progress, scores, report)


def save_requested_plan(plan, database):
    if database is None:
        return plan
    try:
        return replace(plan, plan_id=database.save_study_plan(plan))
    except StudyDatabaseError as error:
        print(f"The plan is available for this session. Saving failed. {error}")
        return plan


def handle_plan_command(command, argument, active, database, pyq_report, quiz_results):
    today = date.today()
    if command in {"/plans", "/plan-open"}:
        if database is None:
            raise PlannerError("Connect to PostgreSQL to reopen saved study plans.")
        if command == "/plans":
            plans = database.list_study_plans()
            listing = "\n".join(f"#{plan_id} {subject} | exam {exam}" for plan_id, subject, exam in plans)
            print(listing or "No saved study plans yet.")
            return active
        active = read_saved_plan(database, positive_number(argument, "saved plan ID"))
    elif command == "/plan-demo":
        active = make_demo_plan(today, quiz_results)
    elif command == "/plan":
        active = make_requested_plan(argument, today, database, pyq_report, quiz_results)
        active = save_requested_plan(active, database)
    elif active is None:
        raise PlannerError("Create a study plan with /plan or start with /plan-demo.")
    elif command == "/plan-show" and database is not None and active.plan_id is not None:
        active = read_saved_plan(database, active.plan_id)
    elif command == "/plan-done":
        number = positive_number(argument, "task number")
        updated, changed = complete_task(active, number, today)
        if changed:
            if database is not None and active.plan_id is not None:
                changed = database.mark_plan_task(active.plan_id, number, today)
                active = read_saved_plan(database, active.plan_id)
            else:
                active = updated
        print(f"Task #{number} marked completed." if changed else f"Task #{number} was already completed.")

    print_plan(active, today)
    return active
