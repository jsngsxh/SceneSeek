FROM node:24-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ffmpeg python3-venv zip \
    && apt-get clean

RUN python3 -m venv /opt/translation \
    && /opt/translation/bin/pip install --no-cache-dir ctranslate2==4.6.0 sentencepiece==0.2.1 numpy==2.2.6
COPY translation-model.py /opt/translation/
RUN python3 /opt/translation/translation-model.py /opt/translation/model

ENV SCENESEEK_TRANSLATION_MODEL=/opt/translation/model SCENESEEK_TRANSLATION_PYTHON=/opt/translation/bin/python
WORKDIR /app
COPY server.mjs railway-start.sh translate.py ./
COPY public/ ./public/

EXPOSE 8080
CMD ["sh", "railway-start.sh"]
