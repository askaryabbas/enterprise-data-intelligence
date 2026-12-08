from ai_engineering.data_loader import DocumentLoader
from ai_engineering.data_processor import DocumentProcessor
from ai_engineering.models import ProcessingResult
from ai_engineering.repository import DocumentRepository


class IngestionPipeline:
    def __init__(
        self,
        loader: DocumentLoader,
        processor: DocumentProcessor,
        repository: DocumentRepository,
    ):

        self.loader = loader

        self.processor = processor

        self.repository = repository

    def run(self) -> ProcessingResult:

        records = self.loader.load()

        result = self.processor.process(records)

        self.repository.save(result)

        return result
