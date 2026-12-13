from contextlib import closing

from enterprise_data_intelligence.decorators import measure_time
from enterprise_data_intelligence.sources.base import DataSource
from enterprise_data_intelligence.stream_processor import StreamingProcessor
from enterprise_data_intelligence.stream_repository import StreamingRepository


class StreamingPipeline:
    def __init__(
        self,
        source: DataSource,
        processor: StreamingProcessor,
        repository: StreamingRepository,
    ):

        self.source = source
        self.processor = processor
        self.repository = repository

    @measure_time
    def run(self) -> dict:

        source_records = self.source.records()
        with closing(source_records):
            processed_records = self.processor.process(source_records)

            with closing(processed_records):
                return self.repository.save(processed_records)
