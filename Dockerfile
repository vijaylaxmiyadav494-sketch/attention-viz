FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir flask gunicorn
COPY data.py model.py app.py ./
COPY static static
COPY checkpoints/model.pt checkpoints/model.pt
ENV PORT=7860
CMD gunicorn -w 1 -b 0.0.0.0:$PORT app:app
