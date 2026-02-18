# This is an example Dockerfile that builds a minimal container for running LK Agents
# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.11.6
FROM python:${PYTHON_VERSION}-slim
# Keeps Python from buffering stdout and stderr to avoid situations where
# the application crashes without emitting any logs due to buffering.
ENV PYTHONUNBUFFERED=1
# Create a non-privileged user that the app will run under.
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/home/appuser" \
    --shell "/sbin/nologin" \
    --uid "${UID}" \
    appuser
# Install gcc, cmake and other build dependencies.
RUN apt-get update && \
    apt-get install -y \
    gcc \
    cmake \
    make \
    libfftw3-dev \
    python3-dev \
    git \
    && rm -rf /var/lib/apt/lists/*
USER appuser
# Ensure user-level pip binaries (like newrelic-admin) are on PATH
ENV PATH=/home/appuser/.local/bin:$PATH
RUN mkdir -p /home/appuser/.cache
RUN chown -R appuser /home/appuser/.cache
WORKDIR /home/appuser
COPY requirements.txt .
RUN python -m pip install --user --no-cache-dir -r requirements.txt
# 🔹 Install New Relic Python agent
RUN python -m pip install --user --no-cache-dir newrelic
# 🔹 Generate New Relic config at build time (hard-coded key for now)
RUN newrelic-admin generate-config "eu01xx723a66364c712ec68975b3c88cFFFFNRAL" newrelic.ini
# Optional: set app name via env var (overrides config app_name)
ENV NEW_RELIC_APP_NAME="AI Caller Service"
ENV NEW_RELIC_CONFIG_FILE=/home/appuser/newrelic.ini
# Copy app code
COPY . .
# ensure that any dependent models are downloaded at build-time
RUN python agent.py download-files
# expose healthcheck port
EXPOSE 8081
# ✅ Run the application normally; New Relic will be initialized in code
CMD ["python", "agent.py", "start"]