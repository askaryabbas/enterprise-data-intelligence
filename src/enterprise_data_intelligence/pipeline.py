from enterprise_data_intelligence.data_loader import DocumentLoader
from enterprise_data_intelligence.data_processor import DocumentProcessor
from enterprise_data_intelligence.models import ProcessingResult
from enterprise_data_intelligence.repository import DocumentRepository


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
