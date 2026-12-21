# syntax=docker/dockerfile:1
FROM python:3.13-slim-trixie

RUN apt-get update \
    && apt-get install -y --no-install-recommends libcurl4t64 libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin study \
    && mkdir -p /opt/study-agent-local-runtime/bin /opt/study-agent-local-runtime/models \
    && chown study:study /opt/study-agent-local-runtime

ADD --checksum=sha256:01569be8fbcf385b6107606ba4c28e979722104abd0b0b15db4b79dfd3ec48d8 \
    https://github.com/ggml-org/llama.cpp/releases/download/b7793/llama-b7793-bin-ubuntu-x64.tar.gz /tmp/llama.tar.gz
RUN tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /opt/study-agent-local-runtime/bin \
    && rm /tmp/llama.tar.gz

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LD_LIBRARY_PATH=/opt/study-agent-local-runtime/bin
WORKDIR /opt/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py schema.sql ./
COPY .streamlit .streamlit
COPY study_materials study_materials

USER study
EXPOSE 8501
CMD ["python", "run_local.py", "--web", "--web-address", "0.0.0.0"]
