# API service image. Models run as separate servers (vLLM on GPU / mlx_lm.server on Mac),
# so this image stays small and scales horizontally.
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[service]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels
USER app
WORKDIR /home/app
ENV CLAIMCASCADE_LOG_JSON=true PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "--factory", "claimcascade.service.app:app_factory", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--proxy-headers"]
