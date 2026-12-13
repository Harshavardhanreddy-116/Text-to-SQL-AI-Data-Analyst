FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
COPY app.py cli.py ./
ENV PYTHONPATH=/app/src
EXPOSE 8000 8501
# REST API by default; for the UI run:  docker run -p 8501:8501 --env-file .env <image> streamlit run app.py --server.address 0.0.0.0
CMD ["uvicorn", "sqlagent.api:app", "--host", "0.0.0.0", "--port", "8000"]