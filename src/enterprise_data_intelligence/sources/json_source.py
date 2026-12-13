from collections.abc import Iterator
from pathlib import Path

from enterprise_data_intelligence.data_loader import DocumentLoader
from enterprise_data_intelligence.sources.base import DataSource


class JSONSource(DataSource):
    def __init__(self, file_path: Path):
        self.loader = DocumentLoader(file_path)

    def records(self) -> Iterator[object]:
        for record in self.loader.load():
            yield record
