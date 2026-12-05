"""Ролі типових клієнтів для таблиць звіту (беруться з credit_model.CLIENTS)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "project3_credit_scoring"))
from credit_model import CLIENTS  # noqa: E402

WHO = {name: who for name, (who, _, _) in CLIENTS.items()}
