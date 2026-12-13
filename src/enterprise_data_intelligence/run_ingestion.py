import argparse

from enterprise_data_intelligence.config import PROCESSED_DIR, RAW_DIR
from enterprise_data_intelligence.data_processor import DocumentValidator
from enterprise_data_intelligence.exceptions import EDIError
from enterprise_data_intelligence.sources.api_source import APISource
from enterprise_data_intelligence.sources.json_source import JSONSource
from enterprise_data_intelligence.sources.jsonl_source import JSONLSource
from enterprise_data_intelligence.stream_pipeline import StreamingPipeline
from enterprise_data_intelligence.stream_processor import StreamingProcessor
from enterprise_data_intelligence.stream_repository import StreamingRepository

OUTPUT_DIR = PROCESSED_DIR


def main() -> int:

    parser = argparse.ArgumentParser(description="EDI ingestion pipeline")

    parser.add_argument("--source", choices=["json", "jsonl", "api"], default="jsonl")

    args = parser.parse_args()

    if args.source == "json":
        source = JSONSource(RAW_DIR / "documents.json")

    elif args.source == "jsonl":
        source = JSONLSource(RAW_DIR / "documents.jsonl")

    else:
        source = APISource(user_ids=(1, 2))

    validator = DocumentValidator()

    processor = StreamingProcessor(validator=validator)

    repository = StreamingRepository(OUTPUT_DIR / args.source)

    pipeline = StreamingPipeline(
        source=source, processor=processor, repository=repository
    )

    print("=" * 50)

    print("Enterprise Data Intelligence v0.4")

    print(f"Source: {args.source.upper()}")

    print("=" * 50)

    try:
        result = pipeline.run()

    except EDIError as error:
        print(f"Ingestion failed: {error}")

        return 1

    print("\nProcessing Statistics")

    for key, value in result["statistics"].items():
        print(f"{key.capitalize()}: {value}")

    print("\nDepartment Summary")

    for name, count in result["departments"].items():
        print(f"{name}: {count}")

    print("\nIngestion completed successfully.")

    print(f"Output: {OUTPUT_DIR / args.source}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
