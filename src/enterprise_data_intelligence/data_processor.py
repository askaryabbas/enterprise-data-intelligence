from enterprise_data_intelligence.exceptions import DocumentValidationError
from enterprise_data_intelligence.models import (
    Document,
    ProcessingResult,
    RejectedRecord,
)


class DocumentValidator:
    REQUIRED_FIELDS = ("id", "title", "department", "content")

    def validate(self, record: object) -> None:

        if not isinstance(record, dict):
            raise DocumentValidationError("Record must be a dictionary")

        for field in self.REQUIRED_FIELDS:
            if field not in record:
                raise DocumentValidationError(f"Missing required field: {field}")

        if type(record["id"]) is not int:
            raise DocumentValidationError("Document ID must be an integer")

        if record["id"] <= 0:
            raise DocumentValidationError("Document ID must be positive")

        for field in ("title", "department", "content"):
            if not isinstance(record[field], str):
                raise DocumentValidationError(f"{field} must be a string")
            if not record[field].strip():
                raise DocumentValidationError(f"{field} cannot be empty")


class DocumentProcessor:
    DEPARTMENT_MAPPING = {
        "hr": "HR",
        "it": "IT",
        "finance": "Finance",
        "engineering": "Engineering",
        "marketing": "Marketing",
    }

    def __init__(self, validator: DocumentValidator):

        self.validator = validator

    def clean(self, record: dict) -> Document:

        department = record["department"].strip()

        normalized_department = self.DEPARTMENT_MAPPING.get(
            department.lower(), department.title()
        )

        return Document(
            id=record["id"],
            title=record["title"].strip(),
            department=normalized_department,
            content=record["content"].strip(),
        )

    def process(self, records: list) -> ProcessingResult:

        result = ProcessingResult(total=len(records))

        seen_ids = set()

        for record in records:
            try:
                self.validator.validate(record)

            except DocumentValidationError as error:
                result.rejected.append(
                    RejectedRecord(record=record, reason=str(error), category="invalid")
                )

                continue

            document_id = record["id"]

            if document_id in seen_ids:
                result.rejected.append(
                    RejectedRecord(
                        record=record,
                        reason=(f"Duplicate document ID: {document_id}"),
                        category="duplicate",
                    )
                )

                continue

            document = self.clean(record)

            result.documents.append(document)

            seen_ids.add(document_id)

        return result


def filter_by_department(documents: list[Document], department: str) -> list[Document]:

    target = department.strip().casefold()

    return [
        document for document in documents if document.department.casefold() == target
    ]


def summarize_departments(documents: list[Document]) -> dict[str, int]:

    summary = {}

    for document in documents:
        department = document.department

        summary[department] = summary.get(department, 0) + 1

    return summary
