from datetime import datetime
import json
from math import isfinite
import operator
from pathlib import Path
import re


STUDY_FOLDER = Path(__file__).resolve().parent / "study_materials"
MAX_FILE_BYTES = 12_000
OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}


def calculate(operation, left, right):
    if not isinstance(operation, str) or operation not in OPERATIONS:
        return {"error": "Choose add, subtract, multiply, or divide."}
    if type(left) not in (int, float) or type(right) not in (int, float):
        return {"error": "The calculator needs two numbers."}

    try:
        if isfinite(left) and isfinite(right):
            result = OPERATIONS[operation](left, right)
            if isfinite(result):
                return {"result": result}
    except ZeroDivisionError:
        return {"error": "Division by zero is undefined."}
    except OverflowError:
        pass
    return {"error": "The calculator needs a finite number within its supported range."}


def current_datetime():
    return {"local_datetime": datetime.now().astimezone().isoformat(timespec="seconds")}


def read_study_file(filename):
    if (
        not isinstance(filename, str)
        or any(character in filename for character in "/\\:\0")
        or not filename.lower().endswith(".txt")
    ):
        return {"error": "Give the name of a .txt file in study_materials."}

    path = STUDY_FOLDER / filename
    try:
        if path.resolve() != path or not path.is_file():
            return {"error": "That .txt file is unavailable in study_materials."}
        with path.open("rb") as file:
            content = file.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES:
            return {"error": f"Choose a text file of at most {MAX_FILE_BYTES} bytes."}
        text = content.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError, ValueError, RuntimeError):
        return {"error": "The file could not be read. Use a regular UTF-8 text file."}

    return {"filename": filename, "text": text}


def search_study_file(filename, phrase):
    if not isinstance(phrase, str) or not phrase.strip():
        return {"error": "Enter a word or phrase to look for."}

    document = read_study_file(filename)
    if "error" in document:
        return document

    query = phrase.strip().casefold()
    matches = []
    for line_number, line in enumerate(document["text"].splitlines(), start=1):
        if query in line.casefold():
            matches.append({"line": line_number, "text": line.strip()})

    return {"filename": filename, "match_count": len(matches), "matches": matches[:10]}


def tool_definition(name, description, properties):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOL_DEFINITIONS = [
    tool_definition(
        "calculate",
        "Do arithmetic on two numbers. For subtraction and division, use left then right.",
        {
            "operation": {"type": "string", "enum": list(OPERATIONS)},
            "left": {"type": "number"},
            "right": {"type": "number"},
        },
    ),
    tool_definition(
        "current_datetime",
        "Get the current local date and time on the computer running the study agent.",
        {},
    ),
    tool_definition(
        "read_study_file",
        "Read a named .txt file from study_materials when the student asks to use it.",
        {"filename": {"type": "string"}},
    ),
    tool_definition(
        "search_study_file",
        "Find a word or phrase in a named .txt file and return matching line numbers.",
        {"filename": {"type": "string"}, "phrase": {"type": "string"}},
    ),
]

TOOL_HANDLERS = {
    "calculate": calculate,
    "current_datetime": current_datetime,
    "read_study_file": read_study_file,
    "search_study_file": search_study_file,
}


def run_tool(name, raw_arguments, student_request=""):
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": "That tool is unavailable."}

    try:
        arguments = json.loads(raw_arguments)
        if not isinstance(arguments, dict):
            return {"error": "Tool arguments must be a JSON object."}
        if name in {"read_study_file", "search_study_file"}:
            filename = arguments.get("filename")
            if not isinstance(filename, str) or not filename or not re.search(
                rf"(?<![\w.-]){re.escape(filename)}(?![\w-]|\.[\w.])", student_request, re.IGNORECASE,
            ):
                return {"error": "The student must name the study file in the current request."}
        return handler(**arguments)
    except (TypeError, ValueError):
        return {"error": "The tool arguments were invalid."}
