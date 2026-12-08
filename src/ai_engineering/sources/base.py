from abc import ABC, abstractmethod
from collections.abc import Iterator


class DataSource(ABC):
    @abstractmethod
    def records(self) -> Iterator:
        """Yield raw records from a data source."""
        pass
