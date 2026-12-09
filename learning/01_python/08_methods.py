"""Instance, class and static methods, and a property."""


class Document:
    count = 0  # class attribute: shared by every instance

    def __init__(self, doc_id: int, title: str, content: str):
        self.doc_id = doc_id  # instance attributes: one copy per object
        self.title = title
        self.content = content
        Document.count += 1

    def summary(self, max_words: int = 4) -> str:  # instance method: uses self
        words = self.content.split()
        return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")

    @property
    def word_count(self) -> int:  # read like an attribute: doc.word_count
        return len(self.content.split())

    @classmethod
    def from_dict(cls, record: dict) -> "Document":  # alternative constructor
        return cls(record["id"], record["title"], record["content"])

    @staticmethod
    def is_valid_id(value: object) -> bool:  # utility; needs neither self nor cls
        return isinstance(value, int) and value > 0


leave = Document(101, "Leave Policy", "Employees receive 20 paid leave days annually.")
refund = Document.from_dict(
    {"id": 102, "title": "Refund Policy", "content": "Refunds within 30 days."}
)

print(leave.summary())
print(refund.title, "| words:", refund.word_count)
print("valid ids:", Document.is_valid_id(101), Document.is_valid_id("109"))
print("documents created:", Document.count)
