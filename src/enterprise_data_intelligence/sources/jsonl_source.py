import json
from collections.abc import Iterator
from pathlib import Path

from enterprise_data_intelligence.exceptions import DataLoadError
from enterprise_data_intelligence.sources.base import DataSource


class JSONLSource(DataSource):
    def __init__(self, file_path: Path):
        self.file_path = file_path

    def records(self) -> Iterator[object]:
        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise DataLoadError(
                            f"Invalid JSON on line {line_number}"
                        ) from error

                    yield record

        except (OSError, UnicodeError) as error:
            raise DataLoadError(f"Cannot read {self.file_path}") from error
