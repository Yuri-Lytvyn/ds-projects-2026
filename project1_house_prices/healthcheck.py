"""Перевірка стану контейнера для Docker HEALTHCHECK: відповідає REST API або сайт Streamlit."""
import sys
import urllib.request

API_PORT = sys.argv[1] if len(sys.argv) > 1 else "5000"
for url in (f"http://localhost:{API_PORT}/health", "http://localhost:8501/_stcore/health"):
    try:
        urllib.request.urlopen(url, timeout=3)
        sys.exit(0)
    except Exception:
        pass
sys.exit(1)
