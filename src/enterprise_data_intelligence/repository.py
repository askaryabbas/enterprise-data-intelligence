import json
from dataclasses import asdict
from pathlib import Path

from enterprise_data_intelligence.exceptions import DataSaveError
from enterprise_data_intelligence.models import ProcessingResult


class DocumentRepository:
    def __init__(self, output_directory: Path):

        self.output_directory = output_directory

    def _write_json(self, file_name: str, data: list) -> None:

        file_path = self.output_directory / file_name

        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)

            with file_path.open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=4, ensure_ascii=False)

        except (OSError, TypeError, ValueError) as error:
            raise DataSaveError(f"Cannot save {file_path}: {error}") from error

    def save(self, result: ProcessingResult) -> None:

        documents = [asdict(document) for document in result.documents]

        rejected = [asdict(record) for record in result.rejected]

        self._write_json("documents.json", documents)

        self._write_json("rejected.json", rejected)
