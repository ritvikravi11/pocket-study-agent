from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from pdf_study import PdfStudyError, read_pdf_pages


QUESTION_START = re.compile(
    r"(?P<prefix>q(?:uestion)?\.?\s*)?(?P<number>\d{1,3})"
    r"(?P<part>[a-z]\b|\s*\([a-z]\))?(?P<delimiter>\s*[.):])?"
    r"(?:\s+|(?<=[:.)])(?!\d)|$)(?P<text>.*)",
    re.IGNORECASE,
)
SUBPART_START = re.compile(r"(?:\(([a-z])\)|([a-z])[.)])\s*(.*)", re.IGNORECASE)
MARKS = re.compile(
    r"(?:^|\s+)(?:\[\s*(\d{1,3})(?:\s+marks?)?\s*\]|\(\s*(\d{1,3})\s+marks?\s*\))\s*$",
    re.IGNORECASE,
)
SECTION = re.compile(r"(?:section|part)\s+[a-z0-9]+(?:\s*[-:]\s*.*)?", re.IGNORECASE)
BOILERPLATE = re.compile(
    r"(?:page\s+\d+(?:\s+(?:of|/)\s*\d+)?|"
    r"(?:time allowed|total marks|maximum marks|course code|instructions?)\s*:.*|"
    r"(?:turn over|end of paper|pyq practice paper.*))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Question:
    paper: str
    label: str
    page: int
    end_page: int
    text: str
    marks: int | None

    @property
    def source(self):
        pages = str(self.page) if self.page == self.end_page else f"{self.page}-{self.end_page}"
        return f"{self.paper}, Q{self.label}, page {pages}"


@dataclass
class QuestionBlock:
    label: str
    page: int
    end_page: int
    lines: list[str]

    def question(self, paper):
        text = " ".join(" ".join(self.lines).split())
        mark_match = MARKS.search(text)
        marks = int(mark_match[1] or mark_match[2]) if mark_match else None
        if mark_match:
            text = text[:mark_match.start()].rstrip()
        if text:
            return Question(paper, self.label, self.page, self.end_page, text, marks)
        return None


@dataclass
class PyqReport:
    paper_count: int
    warnings: list[str]
    topics: dict[str, list[Question]]
    review: list[tuple[Question, list[str]]]
    repeated: list[list[Question]]
    mark_counts: Counter

    @property
    def question_count(self):
        return sum(map(len, self.topics.values())) + len(self.review)


def question_marker(line, current_number):
    match = QUESTION_START.fullmatch(line)
    if match and any(match[name] for name in ("prefix", "part", "delimiter")):
        suffix = (match["part"] or "").strip(" ()").casefold()
        return match["number"], suffix, match["text"].strip()

    subpart = SUBPART_START.fullmatch(line)
    if subpart and current_number:
        return current_number, (subpart[1] or subpart[2]).casefold(), subpart[3].strip()
    return None


def parse_questions(paper, pages):
    questions = []
    current_number = None
    block = None

    def append_question():
        if block is not None:
            value = block.question(paper)
            if value is not None:
                questions.append(value)

    for page_number, page_text in pages:
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line or BOILERPLATE.fullmatch(line):
                continue
            if SECTION.fullmatch(line):
                append_question()
                current_number = None
                block = None
                continue

            marker = question_marker(line, current_number)
            if marker:
                number, suffix, body = marker
                parent_heading = suffix and block is not None and block.label == number
                if not parent_heading:
                    append_question()
                current_number = number
                block = QuestionBlock(number + suffix, page_number, page_number, [body])
            elif block is not None:
                block.lines.append(line)
                block.end_page = page_number

    append_question()
    return questions


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def read_topic_map(folder):
    path = folder / "topics.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise PdfStudyError("Could not read topics.json. See the sample format in the README.") from error
    if not isinstance(raw, dict):
        raise PdfStudyError("topics.json must contain an object mapping topics to lists of phrases.")

    topics = {}
    for topic, phrases in raw.items():
        if (
            not topic.strip()
            or not isinstance(phrases, list)
            or not phrases
            or any(not isinstance(phrase, str) or not words(phrase) for phrase in phrases)
        ):
            raise PdfStudyError("Each topic needs a name and a list of non-empty phrases in topics.json.")
        topics[topic] = {f" {words(phrase)} " for phrase in phrases}
    return topics


def paper_coverage(questions):
    return len({question.paper for question in questions})


def build_report(questions, topic_map, paper_count, warnings):
    topics = defaultdict(list)
    review = []
    by_wording = defaultdict(list)
    mark_counts = Counter()
    for question in questions:
        wording = words(question.text)
        matches = [topic for topic, phrases in topic_map.items()
                   if any(phrase in f" {wording} " for phrase in phrases)]
        if len(matches) == 1:
            topics[matches[0]].append(question)
        else:
            review.append((question, matches))
        repeat_key = question.text.casefold().rstrip(".?! ")
        if repeat_key:
            by_wording[repeat_key].append(question)
        if question.marks is not None:
            mark_counts[question.marks] += 1

    ranked = sorted(
        topics.items(),
        key=lambda item: (-paper_coverage(item[1]), -len(item[1]), item[0].casefold()),
    )
    repeated = [group for group in by_wording.values() if paper_coverage(group) > 1]
    repeated.sort(key=lambda group: (-paper_coverage(group), -len(group)))
    return PyqReport(paper_count, warnings, dict(ranked), review, repeated, mark_counts)


def analyze_papers(folder_name):
    try:
        folder = Path(folder_name).expanduser()
        if not folder.is_dir():
            raise PdfStudyError("Give /pyq a folder containing PDF question papers.")
        topic_map = read_topic_map(folder)
        paths = sorted(
            (path for path in folder.iterdir() if path.suffix.casefold() == ".pdf" and path.is_file()),
            key=lambda path: path.name.casefold(),
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise PdfStudyError("Could not list the PDFs in that folder.") from error
    if not paths:
        raise PdfStudyError("No PDF files were found in that folder.")

    warnings = [] if topic_map else ["Add a topics.json file to group questions by topic."]
    questions = []
    seen_papers = {}
    for path in paths:
        try:
            extracted = parse_questions(path.name, read_pdf_pages(path))
            if not extracted:
                warnings.append(f"{path.name}: no numbered questions were recognized.")
                continue
            with path.open("rb") as paper:
                fingerprint = hashlib.file_digest(paper, "sha256").digest()
        except (PdfStudyError, OSError) as error:
            warnings.append(f"{path.name}: {error}")
            continue
        if fingerprint in seen_papers:
            warnings.append(f"{path.name}: duplicate of {seen_papers[fingerprint]}.")
            continue
        seen_papers[fingerprint] = path.name
        questions.extend(extracted)
    return build_report(questions, topic_map, len(seen_papers), warnings)


def print_report(report):
    print(f"Analyzed {report.paper_count} paper(s) and found {report.question_count} numbered question(s).")
    if report.topics:
        print("\nRevision order by paper coverage, then question count")
        print("Topic | Papers | Questions")
        for topic, questions in report.topics.items():
            print(f"{topic} | {paper_coverage(questions)}/{report.paper_count} | {len(questions)}")

    print(f"Questions needing topic review: {len(report.review)}.")
    print(f"Repeated wording across papers: {len(report.repeated)} group(s).")
    for group in report.repeated:
        print(f"- {group[0].text}")
        print("  " + " / ".join(question.source for question in group))

    if report.mark_counts:
        counts = ", ".join(f"{mark} mark(s): {count}" for mark, count in sorted(report.mark_counts.items()))
        print(f"Questions by explicit marks: {counts}.")
    for warning in report.warnings:
        print(f"Review: {warning}")
    if report.question_count:
        print("Use /pyq-evidence TOPIC or /pyq-evidence review to see the source questions.")


def print_evidence(report, topic):
    if report is None:
        raise PdfStudyError("Run /pyq on a folder before looking up evidence.")
    if topic.casefold() == "review":
        entries = report.review
    else:
        entries = [(question, []) for name, questions in report.topics.items()
                   if not topic or topic.casefold() == name.casefold() for question in questions]
        if not topic:
            entries.extend(report.review)
    if not entries:
        print("No source questions matched that evidence filter.")
        return
    for question, candidates in entries:
        print(f"- {question.source}: {question.text}")
        if candidates:
            print(f"  Possible topics: {', '.join(candidates)}")
