FROM python:3.10-slim

WORKDIR /app

# libgomp потрібна для LightGBM/XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Спершу лише залежності: цей шар кешується і не перебудовується при зміні коду
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY features.py predictor.py app.py streamlit_app.py healthcheck.py metrics.json ./
COPY models ./models
COPY data ./data
COPY figures ./figures
COPY .streamlit ./.streamlit

EXPOSE 5000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD ["python", "healthcheck.py", "5000"]
# За замовчуванням — REST API; сайт: docker run -p 8501:8501 miami-homes streamlit run streamlit_app.py --server.address=0.0.0.0
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
