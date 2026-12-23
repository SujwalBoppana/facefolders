# facefolders web version.
#   docker build -t facefolders .
#   docker run -p 8080:8080 facefolders        # then open http://localhost:8080
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[web,heic]" && apt-get purge -y build-essential && apt-get autoremove -y

# Bake the face model into the image so the first visitor doesn't wait for a download.
RUN python -c "from facefolders import InsightFaceEmbedder; import numpy as np; InsightFaceEmbedder().detect(np.zeros((64,64,3),np.uint8))"

RUN useradd --create-home app && cp -r /root/.insightface /home/app/ && chown -R app /home/app/.insightface
USER app
EXPOSE 8080
CMD ["sh", "-c", "facefolders serve --host 0.0.0.0 --port ${PORT}"]
