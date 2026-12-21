import re

from study_database import StudyDatabaseError


PREFERENCE_KEYS = ("answer style", "examples", "language", "study goal")
PROGRESS_STATUSES = ("pending", "weak", "revising", "completed")
MEMORY_COMMANDS = {"/remember", "/memory", "/forget", "/track", "/progress"}
MAX_RECALLED_TOPICS = 5


def clean_label(text):
    return " ".join(text.split())


def preference_key(label):
    key = clean_label(label).casefold()
    if key not in PREFERENCE_KEYS:
        raise StudyDatabaseError(f"Choose a preference from {', '.join(PREFERENCE_KEYS)}.")
    return key


def handle_memory_command(database, command, argument):
    if database is None:
        raise StudyDatabaseError("Connect to PostgreSQL to use study memory. See the README.")

    if command == "/remember":
        label, separator, value = argument.partition("=")
        value = value.strip()
        if not separator or not value or len(value) > 240:
            raise StudyDatabaseError("Use /remember answer style = your preference (up to 240 characters).")
        key = preference_key(label)
        database.save_preference(key, value)
        print(f"Saved preference: {key}.")
    elif command == "/memory":
        rows = database.list_preferences()
        listing = "\n".join(f"{key}: {value}" for key, value in rows)
        print(listing or "No saved preferences yet.")
    elif command == "/forget":
        key = preference_key(argument)
        if database.delete_preference(key):
            print(f"Removed preference: {key}.")
        else:
            print(f"No saved preference for {key}.")
    elif command == "/track":
        fields = [clean_label(field) for field in argument.split("|")]
        if len(fields) != 3 or any(not field or len(field) > 80 for field in fields):
            raise StudyDatabaseError("Use /track Subject | Topic | status, with up to 80 characters per field.")
        subject, topic, status = fields
        status = status.casefold()
        if status not in PROGRESS_STATUSES:
            raise StudyDatabaseError(f"Choose a status from {', '.join(PROGRESS_STATUSES)}.")
        database.save_progress(subject, topic, status)
        print(f"Saved progress: {subject} / {topic} is {status}.")
    elif command == "/progress":
        rows = database.list_progress(clean_label(argument) or None)
        listing = "\n".join(f"{subject} / {topic}: {status}" for subject, topic, status in rows)
        print(listing or "No matching topics saved yet.")


def search_progress(question, rows):
    question_words = " " + " ".join(re.findall(r"\w+", question.casefold())) + " "

    def mentioned(label):
        words = " ".join(re.findall(r"\w+", label.casefold()))
        return bool(words) and f" {words} " in question_words

    ranked = []
    for subject, topic, status in rows:
        score = 2 * mentioned(topic) + mentioned(subject)
        if score:
            ranked.append((score, subject, topic, status))

    if ranked:
        ranked.sort(key=lambda match: match[0], reverse=True)
        return [(subject, topic, status) for _, subject, topic, status in ranked[:MAX_RECALLED_TOPICS]]

    if any(phrase in question_words for phrase in (" weak topics ", " study progress ", " should i revise ")):
        return [row for row in rows if row[2] == "weak"][:MAX_RECALLED_TOPICS]
    return []


def recall_study_memory(database, question):
    if database is None:
        return {}

    try:
        preferences = dict(database.list_preferences())
        progress = search_progress(question, database.list_progress())
    except StudyDatabaseError as error:
        print(f"Study memory was unavailable for this question. {error}")
        return {}

    memory = {}
    if preferences:
        memory["preferences"] = preferences
    if progress:
        memory["progress"] = [
            {"subject": subject, "topic": topic, "status": status}
            for subject, topic, status in progress
        ]
    return memory
