import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from enterprise_data_intelligence.exceptions import DataSaveError
from enterprise_data_intelligence.models import Document, RejectedRecord


class StreamingRepository:
    def __init__(self, output_directory: Path):
        self.output_directory = output_directory

    @staticmethod
    def _write_record(file, record):

        file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def save(self, records: Iterable[Document | RejectedRecord]) -> dict:

        statistics = {"total": 0, "valid": 0, "invalid": 0, "duplicates": 0}

        departments = Counter()

        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)

            with TemporaryDirectory(dir=self.output_directory) as temporary_directory:
                temporary_path = Path(temporary_directory)

                accepted_path = temporary_path / "documents.jsonl"

                rejected_path = temporary_path / "rejected.jsonl"

                with (
                    accepted_path.open("w", encoding="utf-8") as accepted_file,
                    rejected_path.open("w", encoding="utf-8") as rejected_file,
                ):
                    for record in records:
                        statistics["total"] += 1

                        if isinstance(record, Document):
                            self._write_record(accepted_file, record)

                            statistics["valid"] += 1

                            departments[record.department] += 1

                        else:
                            self._write_record(rejected_file, record)

                            if record.category == "duplicate":
                                statistics["duplicates"] += 1

                            else:
                                statistics["invalid"] += 1

                accepted_path.replace(self.output_directory / "documents.jsonl")

                rejected_path.replace(self.output_directory / "rejected.jsonl")

        except (OSError, TypeError, ValueError) as error:
            raise DataSaveError(f"Cannot save processed records: {error}") from error

        return {"statistics": statistics, "departments": dict(departments)}
