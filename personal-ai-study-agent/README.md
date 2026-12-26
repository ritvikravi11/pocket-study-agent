# Personal AI Study Agent

## Cloud AI with Groq

Set `GROQ_API_KEY` in the server environment and start the browser with `python -m streamlit run web_app.py`. Cloud mode defaults to Groq and uses `openai/gpt-oss-20b`. Set `GROQ_MODEL` to override the chat model when your workflow supports it.

### Hybrid mode with local PDF search

If Nomic embeddings are unavailable to your Groq project, run `python run_local.py --web --hybrid` in the PowerShell window with `GROQ_API_KEY` set. The launcher starts only the local MiniLM server and opens the app at [http://127.0.0.1:8501](http://127.0.0.1:8501). MiniLM creates and searches your PDF vectors on this computer. Groq generates the answer or quiz from the retrieved passages.

Add `--setup` on Windows if the runtime and MiniLM file need to be downloaded. To reuse existing files in a different folder, pass `--runtime-dir "path to study-agent-local-runtime"`. Omit `--hybrid` to run the fully local version.

### Fully cloud mode

On the first PDF query for each upload in cloud mode, the app checks access to Nomic v1.5 and measures its vector size with synthetic text. If Groq returns 404 for `nomic-embed-text-v1_5`, it tries the `nomic-embed-text-v1.5` spelling from Groq's SDK example. The app sends PDF passages only after a spelling works, and it uses that same ID for future queries on the upload. If Groq cannot provide embeddings, local PDF mode is still available. Run `python -B -m groq_api` to check chat and embeddings separately without launching Streamlit.

Cloud tutoring sends your chat and relevant study context to Groq. PDF workflows also send extracted passages. For local mode, run `python run_local.py --web` as before. The local launcher omits cloud API keys from its child processes.

## Local release · Testing and deployment

The app can run on Windows with the downloaded AI models and an existing PostgreSQL server. The optional Docker configuration starts its own PostgreSQL service and enables sign-in. Both routes use local model inference for the tutor, PDF answers, and quiz generation.

### Verify the project

Run the automated checks after installing `requirements.txt`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To include the PostgreSQL account tests, set `STUDY_TEST_DATABASE_URL` to a disposable test database and set `STUDY_TEST_DATABASE_PASSWORD` if needed. These tests create sample students and study records. The test workflow also runs on pushes and pull requests when this project is in GitHub.

### Enable student accounts in the Windows app

Set `STUDY_DATABASE_URL` and the database password as described in the PostgreSQL setup below. Use a PostgreSQL role that can create schemas in this database and tables in `public`. In the same PowerShell window, run:

```powershell
$env:STUDY_REQUIRE_LOGIN = '1'
.\.venv\Scripts\python.exe .\run_local.py --web
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) and select **Create account**. Passwords are stored as Argon2id hashes. Each account uses its own PostgreSQL schema, which is a separate set of tables for its study activity. Existing single-user records remain in the original schema. Sign-in lasts for the browser session. A refresh can require signing in again, and you can reopen your saved plans from the Study plan screen.

### Run the packaged Docker setup on Windows

With Docker Desktop running in Linux-container mode, open PowerShell in the project folder and run:

```powershell
python .\run_docker.py check
python .\run_docker.py up
```

The first run needs internet for software and model downloads. It reuses verified model files if you already set up the native app. The launcher creates `.study-deployment.json` in the project folder and sends the two database credentials to Compose as secrets. Keep that file with the local deployment so the database volume can be reused. The app is available at [http://127.0.0.1:8501](http://127.0.0.1:8501). Use `python .\run_docker.py logs` to see startup logs, and `python .\run_docker.py down` to stop the containers while keeping the database volume.

### Demonstrate the project

1. Create a student account or start the app in single-user mode.
2. Load the DBMS sample. Ask what a primary key does and open the page citation.
3. Analyze the bundled past papers. Check why Normalization is a priority in the source questions.
4. Take a quiz, draft a study plan, approve it, and mark a task complete.
5. Open Progress to see the recorded score and completion. With accounts enabled, sign in as a different student to see a separate workspace.

### How the pieces fit

```mermaid
flowchart LR
    Browser["Study workspace"] --> App["Streamlit and Python"]
    App --> Chat["Qwen answers"]
    App --> Search["MiniLM PDF search"]
    App --> Records["PostgreSQL records"]
```

Python checks PDF types and sizes, verifies citations against extracted text, and caps the agent's tool calls. The terminal agent waits for approval before activating a draft. The Docker setup publishes the browser app to localhost and keeps the model and database services private. This package is for a local demonstration. Public hosting needs a hosting environment, HTTPS, and separate production access controls. Live web research uses the Groq cloud provider; the bundled research demonstration works locally.

## Phase 9 · Browser interface

Open PowerShell in the project folder. With the Python environment set up, install the updated dependencies and run the browser interface.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_local.py --web
```

For the first local model setup, add `--setup` to the second command. Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser. Keep PowerShell open while you study. Press `Ctrl+C` there to close the app.

- **Tutor** lets you chat with the local model or ask questions about an uploaded PDF. Load the sample DBMS notes and try asking what a primary key does. Expand the source to see the page and quote.
- **Quiz** generates short quizzes from your active notes. You can also try the bundled sample and see explanations from the PDF after answering.
- **Past papers** counts questions and repeated wording from your uploaded PDFs. Include a `topics.json` file to group questions by topic, or analyze the bundled DBMS papers to see the format in action.
- **Study plan** drafts a schedule from your exam date, daily study time, and topics. Activate the draft when ready and mark tasks as you finish them.
- **Progress** shows completed plan tasks and quiz scores. Activity stays in the browser session by default. Configure `STUDY_DATABASE_URL` and, if needed, `STUDY_DB_PASSWORD` before launching to save chats, quiz attempts, and plans in PostgreSQL. You can reopen saved plans from the Study plan page. Uploads are read in the running app session.

Streamlit renders the browser screens. The existing Python study modules still read PDFs, verify citations, grade quizzes, and schedule study blocks. The browser app listens on your own computer and uses the local AI models. Run `run_local.py` without `--web` for the terminal tutor and its `/agent` workflow.

## Run the AI locally on Windows x64

Install `requirements.txt` as shown in the setup section below, then run this once from the project folder. It downloads the portable llama.cpp runtime, a Qwen2.5 1.5B chat model, and a small MiniLM search model to the `study-agent-local-runtime` folder beside the project. The setup verifies each download and uses about 1.3 GB of disk space.

```powershell
.\.venv\Scripts\python.exe .\run_local.py --setup
```

On later runs, use `.\.venv\Scripts\python.exe .\run_local.py`. The models answer on your computer and require no API key or API credits. Try this at the `You:` prompt.

```text
/load study_materials/sample_dbms.pdf
/agent Using my loaded notes, what is the purpose of a primary key?
/exit
```

MiniLM turns the PDF passages and question into vectors for semantic search. Qwen routes the request and writes the answer from the retrieved passages. Python checks that the quoted text appears on the cited page. The current live web research feature uses Groq's browser search tool. `/research-demo` works locally.

## Phase 8 · Connect the study workflows with LangGraph

Use `/agent` when you want to describe your task in normal language. LangGraph runs a router, follows the branch for that task, and pauses for approval before activating a study plan.

### Try the offline workflow

Install the packages in Step 1, then start the tutor with `.\.venv\Scripts\python.exe .\study_agent.py`. At the `You:` prompt, enter `/agent-demo`. LangGraph uses the bundled DBMS practice papers to draft a five-day plan and displays the draft. Enter `y` to activate it or `n` to decline. Enter `/plan-show` to see the active plan.

The demo runs in your terminal with the real graph and a fixed practice request. You can use it without an Groq key or a database connection.

### Let the router choose a workflow

Set `GROQ_API_KEY` using Step 5 and try the following commands. Replace the example exam date with your own.

```text
/load study_materials/sample_dbms.pdf
/agent Explain the purpose of a primary key using my loaded notes.
/agent Make a two-question quiz about normalization from my notes.
/pyq study_materials/sample_pyq
/agent Show me the evidence for normalization in my past papers.
/agent Make me a DBMS revision plan for 2027-01-15. I have 90 minutes per day. Use the latest past-paper report and add Relational Algebra.
```

The router can select the regular tutor, PDF answers, past-paper evidence, a quiz, web research, a web-versus-notes comparison, or a plan. It uses the PDF and past-paper report you already selected with `/load` and `/pyq`. For a plan, give your subject, exam date, and daily study time. With PostgreSQL connected, approving a regular agent plan also saves it.

### What the graph does

```mermaid
flowchart TD
    Start["Route request"] --> Action["Run selected study workflow"]
    Start --> Draft["Draft revision plan"]
    Draft --> Approval["Ask for approval"]
    Approval -->|Yes| Activate["Activate plan"]
    Approval -->|No| Stop["Close draft"]
```

- A **node** is a step, such as routing the request or drafting a plan. A **conditional edge** chooses the next step based on the route or your approval.
- **State** is the small record the graph carries between steps. It holds the selected route, the draft if there is one, and the steps taken. The terminal prints the steps as a workflow trace.
- An **interrupt** pauses at the approval node. An in-memory **checkpoint** keeps the draft until you answer. `Command(resume=...)` continues that same run with your choice.
- The router can retry once when the API returns a temporary gateway or server-unavailable error. The approved plan is saved in its own step after the pause.

Open `study_workflow.py` to follow the nodes from `build_graph()` through `run_workflow()`. [LangGraph graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

## Research with web sources

The tutor can look up an academic question on the web and show links beside the relevant claims. You can also load a PDF and compare its passages with what the web sources say.

### Try it without an API key

After installing the packages in Step 1, start the tutor with `.\.venv\Scripts\python.exe .\study_agent.py`. At the `You:` prompt, enter `/research-demo`. It shows a prepared answer about primary keys, links to PostgreSQL and Microsoft documentation, and a supporting quote from page 1 of the practice PDF.

### Run a live search

Set `GROQ_API_KEY` using Step 5, then try these commands at the tutor’s `You:` prompt. Open the displayed links to check the web claims against their sources.

```text
/research What is a primary key in SQL, and can it use several columns?
/load study_materials/sample_dbms.pdf
/research-notes What is a primary key in SQL, and can it use several columns?
```

`/research` sends the question to Groq’s web search tool. `/research-notes` runs a public search with the same question, then uses a separate request to compare the web answer with your PDF passages. The PDF excerpts go to Groq for retrieval and comparison. The public search request contains the question you type.

### How the research feature works

| Step | What happens |
|---|---|
| Search | Groq’s web search tool finds public sources for the academic question. |
| Read the citations | The API sends citation annotations alongside the answer. Each annotation supplies a source URL and a location in the answer. Python puts the link beside that location and gives repeated sources the same number. |
| Find note passages | The comparison command reuses the PDF search from Phase 4 to find relevant passages with page numbers. |
| Compare | A separate model request reads the cited web answer and the selected PDF passages. Python checks the returned web reference numbers and verifies that each PDF quote appears in its passage before displaying it. |

Look in `study_research.py` for these steps. If there are no usable web citations, the tutor asks for a more specific question. If the PDF has no relevant evidence, the tutor still shows the cited web answer. The demo uses bundled example data. Live research can use Groq API usage. [Groq browser search](https://console.groq.com/docs/tool-use/built-in-tools/browser-search)

## Build a study plan

The planner turns your exam date, available minutes, and topic list into a revision schedule. It can use your previous-year questions (PYQs), quiz results, and saved study progress to decide what to put first. Planning runs in Python and does not require an Groq key.

### Try a five-day plan

After installing the packages in Step 1, start the tutor with `.\.venv\Scripts\python.exe .\study_agent.py`. At the `You:` prompt, enter these commands one at a time.

```text
/plan-demo
/plan-done 1
/plan-show
```

The demo analyzes the included DBMS practice papers and schedules up to 60 minutes a day for an exam five days away. The first task takes 30 minutes. Marking it done counts those minutes toward today's limit and recalculates the pending schedule.

To see quiz results affect the priorities, run `/quiz-demo` first. Enter **B**, **B**, and **C** as your answers. That gives you **2/3** with a missed Normalization question. Then run `/plan-demo` and look for **PYQ coverage 3/3** and **quiz 0/1 correct** next to Normalization. The demo uses quiz answers from the current tutor session.

### Plan for your exam

Use the first example for your own topic list. Use the second after analyzing the correct subject's papers with `/pyq` and a `topics.json` map. Replace the date with your upcoming exam date.

```text
/plan DBMS | 2027-01-15 | 90 | Normalization, Transactions, Indexing
/pyq study_materials/sample_pyq
/plan DBMS | 2027-01-15 | 90 | @pyq, Relational Algebra
```

Each plan covers one subject and one exam. The third field specifies how many minutes you can study per day. The final field is a comma-separated list of topics. `@pyq` adds the classified topics and paper coverage from the most recent report. Add any syllabus topics that were absent from the papers. If PostgreSQL is connected, you can omit the final field and use the topics already saved for the subject with `/track`.

Quiz scores are matched by topic name, ignoring letter case. With PostgreSQL connected, the planner uses saved scores. Session-only mode uses completed quizzes from the current run. Topic names in your list, PYQ map, and quiz results should match for the evidence to combine.

### How Python makes the schedule

1. **Rank the topics.** The status contributes 4 points for `weak`, 2 for `pending`, 1 for `revising`, and 0 for untracked topics. Python adds three times the share of papers that tested the topic and three times the share of quiz answers you missed for it. The queue covers weak, pending, revising, and untracked topics.
2. **Schedule the work.** The planner starts with one review block per ranked topic. It adds practice if the topic is weak, had a missed quiz question, or appeared in at least half the included papers. Study blocks take up to 30 minutes. If there is room, a final recall block goes on the day before the exam.
3. **Keep the daily total within your budget.** Work is scheduled from today through the day before the exam. If a task cannot fit before the deadline, the app lists it under **Out of time before the exam for**.
4. **Recalculate after finishing tasks.** Enter `/plan-done NUMBER` using the number next to a task. The next view accounts for completed minutes and assigns unfinished tasks to the remaining days. Create a fresh plan to use new PYQ or quiz results when ranking topics.

When PostgreSQL is connected, `/plan` saves the plan automatically. Use `/plans` to find its ID and `/plan-open ID` to reopen it. Use `/plan-show` to see the current schedule. The five-day demo is a temporary practice plan.

## Quiz generation

The tutor can now generate multiple-choice and true-or-false questions from a PDF. After each answer it shows the explanation and the source page. If PostgreSQL is connected, the completed attempt is available later through quiz history and topic scores.

### Try the offline quiz first

After installing the packages in Step 1, start the tutor with `.\.venv\Scripts\python.exe .\study_agent.py`. At the `You:` prompt, type `/quiz-demo`. The program asks three DBMS questions from the bundled practice PDF. Type the letter for your answer and press Enter. This works without an Groq API key.

Try getting one question wrong on purpose. The tutor will show the right answer and the line from the PDF that supports it. At the end, check the score and the topics it suggests reviewing. Use `/cancel` at an answer prompt if you want to stop the quiz and return to the tutor.

### Generate a fresh quiz from a PDF

Set `GROQ_API_KEY` using Step 5. Then type these commands one at a time at the tutor’s `You:` prompt.

```text
/load study_materials/sample_dbms.pdf
/quiz Normalization | 3
```

The part before `|` is the topic, and the number after it is how many questions to request. `/quiz Normalization` requests three by default. You can request between one and eight questions. A short PDF may contain enough material for fewer questions. To use your own notes, load a PDF with selectable text before running `/quiz`.

If you use PostgreSQL, `/quiz-history` shows recent attempts and `/quiz-topics` shows correct and total answers by topic. Completed demo attempts count in these lists too. Each attempt and its results are saved together after the final answer. Use the topic scores as a revision guide alongside the study statuses you set with `/track`.

### How quiz generation works

| Step | What happens |
|---|---|
| Find the notes | Reuses the PDF search from Phase 4 to select passages about your topic. |
| Write questions | Asks the model for a question, choices, an answer key, an explanation, and an exact quote for each item. |
| Check the result | Python checks the answer key, distinct choices, and whether the quote really appears in the selected passage. |
| Grade | Python compares the letter you chose with the answer key. For example, `A` is index 0, and `B` is index 1. |
| Remember the attempt | PostgreSQL can save one row for the attempt and one result per answered question. |

You can read the quote to check that it supports the explanation. The generated quiz sends the question topic and PDF excerpts to Groq. The bundled quiz is graded locally with its built-in answer key. [Groq structured outputs](https://console.groq.com/docs/structured-outputs)

### Practice previous-year question analysis

The PYQ feature reads a folder of previous-year question papers, counts topic frequency, finds repeated wording, and shows which paper and page each question came from. It also runs locally.

After installing the packages in Step 1, start the tutor with `.\.venv\Scripts\python.exe .\study_agent.py`. Enter these commands at the tutor’s `You:` prompt.

```text
/pyq study_materials/sample_pyq
/pyq-evidence Normalization
/pyq-evidence review
```

The three PDFs contain original practice questions with known answer counts for testing, so you can check the result by hand.

| Topic | Papers with this topic | Questions |
|---|---:|---:|
| Normalization | 3 out of 3 | 3 |
| Transactions | 3 out of 3 | 3 |
| Indexing | 2 out of 3 | 2 |
| Keys | 2 out of 3 | 2 |

The example also has two groups of repeated wording and two questions that need topic review. The count shown under **Papers** is coverage. Five questions on one paper count as five questions and one paper.

### Analyze your own papers

1. Put searchable PDF papers from one subject in the same folder. Put one paper in each file and use names that show the year or session.
2. Copy the sample `topics.json` into your papers folder and edit the topic names and phrases to fit your syllabus. An example is below.
3. Start the tutor and type `/pyq "C:\path\to\your paper folder"`. Use `/pyq-evidence TOPIC` to see the exact questions behind a count, or use `/pyq-evidence` to show every parsed question.

```json
{
  "Normalization": ["normalization", "normal form", "3NF"],
  "Transactions": ["transaction", "atomicity", "rollback"]
}
```

Inside each paper, the parser recognizes formats like `Q1.`, `Question 2:`, `3.`, and lettered subparts such as `(a)`. When a numbered heading introduces subparts, each visible subpart counts as a question. Marks counts use explicit endings such as `[5 marks]`, `[5]`, and `(5 marks)`. The report uses the PDF page number.

The topic map matches whole words and phrases without requiring the same capitalization. Questions with zero matches or several matching topics go to **review**. Without a topic map, you can still inspect extracted questions, repeated wording, and marks. Repeated wording ignores differences in case, whitespace, ending punctuation, and recognized marks. Paraphrases can still count toward the same topic when they match its phrases.

The coverage denominator includes papers where the parser recognized at least one question. Review any paper warnings and compare the source questions with the original pages before using the ranking to plan revision. Scanned papers need a text layer. An identical copy of a PDF is counted once.

If you want all earlier features too, use the same Phase 5 or 6 database in Step 3.

### 1. Open PowerShell in the project folder

Extract this ZIP into its own folder. In File Explorer, open the folder containing `study_agent.py`, type `powershell` into the address bar, and press Enter. Use `Get-Location` to check where PowerShell opened.

Create the project’s virtual environment. This keeps your project’s Python packages together.
Use Python 3.11 or later.

```powershell
py -m venv .venv
```

If `py` reports that no Python is installed, use the Python path found on this PC.

```powershell
& "C:\Users\KIIT\AppData\Local\Programs\Python\Python315\python.exe" -m venv .venv
```

Install the three direct dependencies listed in `requirements.txt`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`pypdf` reads PDFs. `psycopg` connects Python to PostgreSQL. `langgraph` runs the workflow steps and checkpoints. [pypdf documentation](https://pypdf.readthedocs.io/en/latest/user/extract-text.html) · [Psycopg installation](https://www.psycopg.org/install/) · [LangGraph installation](https://pypi.org/project/langgraph/)

### 2. Create the project database once

PostgreSQL 19 was found on this PC. The command below assumes your existing server is running locally on its usual port, 5432. If you installed it on a different port, use that port throughout this guide. On a new PC, see the [PostgreSQL Windows installers](https://www.postgresql.org/download/windows/).

```powershell
& "C:\Program Files\PostgreSQL\19\bin\psql.exe" -h 127.0.0.1 -p 5432 -U postgres -d postgres -W
```

Enter the administrative password you picked when installing PostgreSQL. The `postgres=#` prompt means you are now inside `psql`, the program that sends your SQL commands to the server. Run the following lines one at a time.

```sql
CREATE ROLE study_app LOGIN;
\password study_app
CREATE DATABASE study_agent OWNER study_app;
\q
```

Choose a password for `study_app` when prompted. This is the account your Python app uses. The administrator is only needed for setup. `\q` returns you to PowerShell. If you already created the named role and database for this project, skip the creation commands and use the existing app login. [PostgreSQL roles](https://www.postgresql.org/docs/current/sql-createrole.html) · [psql commands](https://www.postgresql.org/docs/current/app-psql.html)

### 3. Connect the tutor to PostgreSQL

Run these lines at the PowerShell prompt. Enter the password for `study_app` at the hidden prompt.

```powershell
$env:STUDY_DATABASE_URL = "postgresql://study_app@127.0.0.1:5432/study_agent"
$studyDbSecret = Read-Host "Enter the study_app database password" -AsSecureString
$env:STUDY_DB_PASSWORD = [System.Net.NetworkCredential]::new("", $studyDbSecret).Password
.\.venv\Scripts\python.exe .\study_agent.py
```

The first line tells Python which account, server, port, and database to use. The password is held in a separate environment variable for this PowerShell window. On the first run, Python reads `schema.sql` and creates the tables. Look for **Connected to PostgreSQL.**

### 4. Try study memory without an Groq key

Enter these lines at the tutor’s `You:` prompt.

```text
/remember answer style = Use short, exam-ready bullet points.
/track DBMS | Normalization | weak
/memory
/progress DBMS
/exit
```

Start the tutor again in the same PowerShell window with `.\.venv\Scripts\python.exe .\study_agent.py`. Use `/memory` and `/progress DBMS` to see that both records survived. Now run the following commands.

```text
/track DBMS | Normalization | completed
/progress DBMS
```

You should see one Normalization entry with the new status. You can use `pending`, `weak`, `revising`, or `completed`. To replace a preference, use `/remember` with the same key. To remove it, type `/forget answer style`.

The preference keys are `answer style`, `examples`, `language`, and `study goal`. For example, `/remember examples = Use examples involving student records` saves one value under `examples`.

### 5. See memory in an AI answer

For cloud AI answers, create an API key in the [Groq Console](https://console.groq.com/keys) and set it in the shell where you launch the app.

Exit the tutor with `/exit` first, then enter the following at the PowerShell prompt. Paste your API key into the hidden prompt. Keep both keys and passwords out of the code and this chat.

```powershell
$studyKey = Read-Host "Paste your Groq API key" -AsSecureString
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $studyKey).Password
.\.venv\Scripts\python.exe .\study_agent.py
```

Ask **Explain DBMS normalization in a way that fits my study preferences.** Look for a line such as `[Study memory: 1 preference(s), 1 topic(s)]`. This confirms which kinds of data were included in the request. PostgreSQL saves the completed exchange, which you can also reopen by chat ID.

```text
/sessions
/resume 1
Give me a simple example using student records.
```

Replace `1` with the actual chat ID. The tutor uses fresh preferences and relevant progress for each ordinary study question. Mention a saved subject or topic when you want the matching progress included. Questions like **What should I revise?** can also use the saved weak topics.

### Short-term and long-term memory

- **Short-term memory** is the current conversation. For example, the tutor uses the previous answer to understand “Give me an example.” Use `/sessions` and `/resume` to revisit a past conversation.
- **Long-term memory** is the preferences and topic statuses you explicitly save. The app looks them up even in a fresh chat. Changing a status from `weak` to `completed` updates the same database row.

For ordinary study questions, the selected records are included in the Groq request as context. The memory commands themselves work locally through PostgreSQL. Use them for study information you are comfortable sharing when you ask for an AI answer.

### What is stored

| Table | What it holds |
|---|---|
| `conversations` | The chat’s ID, title, and timestamps. The title comes from the first question. |
| `messages` | A row for each question and each answer, linked to the chat ID. Completed PDF answers include the verified quotes and page references shown in the transcript. |
| `documents` | The filename, local path, number of pages with text, and when you last loaded the PDF. |
| `study_preferences` | One value for each preference you save. |
| `study_progress` | One status for each subject and topic pair. |
| `quiz_attempts` | One row per finished quiz, with its title and source PDF. |
| `quiz_responses` | One result per question, with its topic and whether you got it right. |
| `study_plans` | The exam date, daily budget, and evidence used to set topic priorities. |
| `study_plan_tasks` | Ordered study blocks and their completion dates. |

PostgreSQL commits your question and answer together in one **transaction**. A transaction is a group of database operations that succeed together or roll back together. This prevents a database write error from leaving half an exchange in a chat. PDF contents and search vectors are still held in memory for the active PDF. Reload a PDF with `/load` to search it after reopening the app.

### Where to look in the code

- `schema.sql` defines the tables. The progress table uses a **composite primary key**, which means the subject and topic together identify a row.
- `study_database.py` connects to PostgreSQL and defines operations such as `save_turn()` and `load_messages()`. A `%s` in a query is a placeholder. Psycopg binds your text as a value when it runs the query. [Psycopg query parameters](https://www.psycopg.org/psycopg3/docs/basic/params.html)
- `study_memory.py` handles the new commands and chooses relevant progress records for the next question.
- `pyq_analysis.py` extracts numbered questions, applies the topic map, and counts paper coverage and question frequency. The source page is recorded during extraction.
- `study_quiz.py` generates or loads questions, validates them against the notes, and runs the interactive quiz.
- `study_planner.py` ranks topics, makes a study schedule within the daily budget, and recalculates it from completed tasks.
- `study_research.py` calls web search, shows citation URLs, and compares the web answer with verified PDF passages.
- `study_workflow.py` runs the request router, conditional graph branches, retries, and the plan approval checkpoint.
- `study_agent.py` reads the latest study context before sending the request. Without `STUDY_DATABASE_URL`, the tutor opens in session-only mode.

Look for `ON CONFLICT ... DO UPDATE` in the database file. This is called an **upsert**. PostgreSQL inserts the first record for a key and updates it when you save the same key again. [PostgreSQL upsert](https://www.postgresql.org/about/featurematrix/detail/upsert-insert-on-conflict-do/)

### Command reference

| Command | What it does |
|---|---|
| `/agent STUDY REQUEST` | Routes a plain-language request to a study workflow. |
| `/agent-demo` | Runs the offline LangGraph planning and approval example. |
| `/research QUESTION` | Searches the web and shows an answer with cited links. |
| `/research-notes QUESTION` | Compares the cited web findings with a PDF loaded using `/load`. |
| `/research-demo` | Shows the offline example with web links and PDF quotes. |
| `/plan SUBJECT \| DATE \| MINUTES \| TOPICS` | Builds an exam revision schedule. |
| `/plan-demo` | Opens a temporary five-day plan based on the practice papers. |
| `/plan-show` | Shows the active plan and its pending tasks. |
| `/plan-done NUMBER` | Marks a task complete and recalculates the schedule. |
| `/plans` | Lists recently saved plans in PostgreSQL. |
| `/plan-open ID` | Opens a saved plan from PostgreSQL. |
| `/quiz TOPIC \| COUNT` | Generates multiple-choice or true-or-false questions from the loaded PDF. |
| `/quiz-demo` | Runs the bundled three-question DBMS quiz. |
| `/quiz-history` | Shows recent scores and their source PDFs from PostgreSQL. |
| `/quiz-topics` | Counts correct and total quiz answers for each topic in PostgreSQL. |
| `/pyq FOLDER` | Analyzes the PDF papers in a folder. |
| `/pyq-evidence TOPIC` | Shows the paper, page, and question text behind a topic count. |
| `/pyq-evidence review` | Shows questions needing a topic label and any matching topics. |
| `/sessions` | Lists the 20 most recently updated saved chats. |
| `/resume ID` | Displays the saved transcript and reopens the chat. |
| `/new` | Starts a fresh chat. |
| `/remember answer style = Short bullet points` | Saves or replaces your answer style. |
| `/memory` | Shows your saved preferences. |
| `/forget answer style` | Removes the saved answer style. |
| `/track DBMS \| Normalization \| weak` | Records or updates a topic’s status. |
| `/progress DBMS` | Lists DBMS topics and statuses. Use `/progress` for all subjects. |
| `/documents` | Lists the 20 most recently loaded PDFs recorded by PostgreSQL. |
| `/load path.pdf` | Loads a text-based PDF from your computer. |
| `/find third normal form` | Finds matching PDF passages locally. |
| `/pdf What does third normal form address?` | Uses Groq embeddings and the tutor to answer from the current PDF. |
| `/exit` | Closes the tutor. |

Open a fresh PowerShell window and repeat the environment-variable setup if the tutor starts in session-only mode unexpectedly. If it cannot connect, first check that PostgreSQL is running and that the port and app password match Step 2.

