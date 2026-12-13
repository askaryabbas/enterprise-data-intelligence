from collections.abc import Iterable, Iterator

from enterprise_data_intelligence.data_processor import (
    DocumentProcessor,
    DocumentValidator,
)
from enterprise_data_intelligence.exceptions import DocumentValidationError
from enterprise_data_intelligence.models import Document, RejectedRecord


class StreamingProcessor:
    def __init__(self, validator: DocumentValidator):
        self.validator = validator
        self.cleaner = DocumentProcessor(validator=validator)

    def process(self, records: Iterable[object]) -> Iterator[Document | RejectedRecord]:
        seen_ids = set()
        for record in records:
            try:
                self.validator.validate(record)
            except DocumentValidationError as error:
                yield RejectedRecord(
                    record=record, reason=str(error), category="invalid"
                )

                continue

            document_id = record["id"]

            if document_id in seen_ids:
                yield RejectedRecord(
                    record=record,
                    reason=(f"Duplicate document ID: {document_id}"),
                    category="duplicate",
                )

                continue

            document = self.cleaner.clean(record)

            seen_ids.add(document_id)

            yield document
