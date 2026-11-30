
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8201

CMD ["streamlit", "run", "App/app.py", "--server.address=0.0.0.0", "--server.port=8201"]
