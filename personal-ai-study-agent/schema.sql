CREATE TABLE IF NOT EXISTS conversations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id BIGINT NOT NULL REFERENCES conversations(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    kind TEXT NOT NULL CHECK (kind IN ('chat', 'pdf')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS messages_conversation_order
    ON messages (conversation_id, id);

CREATE TABLE IF NOT EXISTS documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    pages_with_text INTEGER NOT NULL CHECK (pages_with_text > 0),
    last_loaded_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS study_preferences (
    preference_key TEXT PRIMARY KEY,
    preference_value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS study_progress (
    subject_key TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    subject TEXT NOT NULL,
    topic TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'weak', 'revising', 'completed')),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (subject_key, topic_key)
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    topic TEXT NOT NULL,
    source_name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS quiz_responses (
    attempt_id BIGINT NOT NULL REFERENCES quiz_attempts(id),
    question_number INTEGER NOT NULL CHECK (question_number > 0),
    topic TEXT NOT NULL,
    is_correct BOOLEAN NOT NULL,
    PRIMARY KEY (attempt_id, question_number)
);

CREATE TABLE IF NOT EXISTS study_plans (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    subject TEXT NOT NULL,
    starts_on DATE NOT NULL,
    exam_date DATE NOT NULL CHECK (exam_date > starts_on),
    daily_minutes INTEGER NOT NULL CHECK (daily_minutes BETWEEN 1 AND 1440),
    priorities JSONB NOT NULL CHECK (jsonb_typeof(priorities) = 'array')
);

CREATE TABLE IF NOT EXISTS study_plan_tasks (
    plan_id BIGINT NOT NULL REFERENCES study_plans(id),
    task_number INTEGER NOT NULL CHECK (task_number > 0),
    topic TEXT NOT NULL,
    activity TEXT NOT NULL CHECK (activity IN ('Review', 'Practice', 'Recall')),
    minutes INTEGER NOT NULL CHECK (minutes BETWEEN 1 AND 30),
    completed_on DATE,
    PRIMARY KEY (plan_id, task_number)
);
