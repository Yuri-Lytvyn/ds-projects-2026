FROM python:3.10-slim

WORKDIR /app

# libgomp потрібна для LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Спершу лише залежності: цей шар кешується і не перебудовується при зміні коду
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY walmart_features.py forecaster.py app.py streamlit_app.py healthcheck.py metrics.json ./
COPY models ./models
COPY data/walmart_exam.csv ./data/walmart_exam.csv
COPY figures ./figures
COPY .streamlit ./.streamlit

EXPOSE 5001 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD ["python", "healthcheck.py", "5001"]
# За замовчуванням — REST API; сайт: docker run -p 8501:8501 walmart-demand streamlit run streamlit_app.py --server.address=0.0.0.0
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "--workers", "2", "--timeout", "120", "app:app"]
