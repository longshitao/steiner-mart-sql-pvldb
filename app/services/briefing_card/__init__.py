"""DuckDB 切片只读打开工具（最小子集）。"""

from app.services.briefing_card.errors import BriefingCardError
from app.services.briefing_card.open_dataset import open_dataset

__all__ = ["BriefingCardError", "open_dataset"]
