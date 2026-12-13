import json
from pathlib import Path

from enterprise_data_intelligence.exceptions import DataLoadError


class DocumentLoader:
    def __init__(self, file_path: Path):

        self.file_path = file_path

    def load(self) -> list:

        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                records = json.load(file)

        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise DataLoadError(f"Cannot load {self.file_path}: {error}") from error

        if not isinstance(records, list):
            raise DataLoadError("Source data must be a JSON array")

        return records
