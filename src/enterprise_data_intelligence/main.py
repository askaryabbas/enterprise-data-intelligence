from enterprise_data_intelligence.config import PROCESSED_DIR, RAW_DIR
from enterprise_data_intelligence.data_loader import DocumentLoader
from enterprise_data_intelligence.data_processor import (
    DocumentProcessor,
    DocumentValidator,
    summarize_departments,
)
from enterprise_data_intelligence.exceptions import EDIError
from enterprise_data_intelligence.pipeline import IngestionPipeline
from enterprise_data_intelligence.repository import DocumentRepository


def main() -> int:

    loader = DocumentLoader(RAW_DIR / "documents.json")

    validator = DocumentValidator()

    processor = DocumentProcessor(validator=validator)

    repository = DocumentRepository(PROCESSED_DIR)

    pipeline = IngestionPipeline(
        loader=loader, processor=processor, repository=repository
    )

    print("=" * 50)
    print("Enterprise Data Intelligence v0.3")
    print("=" * 50)

    try:
        result = pipeline.run()
    except EDIError as error:
        print(f"Pipeline failed: {error}")
        return 1

    print("\nProcessing Statistics")
    for key, value in result.statistics.items():
        print(f"{key.capitalize()}: {value}")

    print("\nDepartment Summary")
    departments = summarize_departments(result.documents)
    for department, count in departments.items():
        print(f"{department}: {count}")

    print("\nRejected Records")
    for rejected in result.rejected:
        print(f"[{rejected.category.upper()}] {rejected.reason}")

    print("\nPipeline completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
