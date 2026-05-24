FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        swig \
        libsdl2-dev \
        libsdl2-image-dev \
        libsdl2-mixer-dev \
        libsdl2-ttf-dev \
        libfreetype6-dev \
        libportmidi-dev \
        libjpeg-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY rl_dqn ./rl_dqn
COPY configs ./configs

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -e .

CMD ["sh", "-c", "python -m rl_dqn.compare_dqn --config configs/dqn.yaml && python -m rl_dqn.report_results --runs-dir runs/dqn_compare && cat runs/dqn_compare/results_report.md"]
