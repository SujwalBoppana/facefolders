# facefolders web version.
#   docker build -t facefolders .
#   docker run -p 8080:8080 facefolders        # then open http://localhost:8080
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=8080
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# InsightFace pulls in the desktop build of OpenCV, which needs X11 and OpenGL system
# libraries that slim images don't have. Swap it for the headless build, which needs none.
RUN pip install ".[web,heic]" \
    && pip uninstall -y opencv-python \
    && pip install --no-deps --force-reinstall opencv-python-headless \
    && python -c "import cv2; print('OpenCV', cv2.__version__)"

# Bake the face model into the image so the first visitor doesn't wait for a download.
RUN python -c "from facefolders import InsightFaceEmbedder; InsightFaceEmbedder().load()"

RUN useradd --create-home app && cp -r /root/.insightface /home/app/ && chown -R app /home/app/.insightface
USER app
EXPOSE 8080
CMD ["sh", "-c", "facefolders serve --host 0.0.0.0 --port ${PORT}"]
