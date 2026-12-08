from dataclasses import dataclass, field


@dataclass
class Document:
    id: int
    title: str
    department: str
    content: str

    def word_count(self) -> int:
        return len(self.content.split())


@dataclass
class RejectedRecord:
    record: object
    reason: str
    category: str


@dataclass
class ProcessingResult:
    total: int = 0
    documents: list[Document] = field(default_factory=list)
    rejected: list[RejectedRecord] = field(default_factory=list)

    @property
    def statistics(self) -> dict[str, int]:
        return {
            "total": self.total,
            "valid": len(self.documents),
            "invalid": sum(record.category == "invalid" for record in self.rejected),
            "duplicates": sum(
                record.category == "duplicate" for record in self.rejected
            ),
        }
