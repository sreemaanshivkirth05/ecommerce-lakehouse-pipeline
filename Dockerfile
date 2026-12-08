# Airflow image with the pipeline's own dependencies baked in.
#
# Installing requirements at build time rather than through
# _PIP_ADDITIONAL_REQUIREMENTS keeps container start-up fast and makes the
# dependency set reproducible.

FROM apache/airflow:3.0.2-python3.12

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libpq-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements.txt /tmp/requirements.txt
# Airflow itself is already in the base image and must not be resolved again.
RUN sed -i '/^apache-airflow/d' /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

ENV PYTHONPATH=/opt/airflow
