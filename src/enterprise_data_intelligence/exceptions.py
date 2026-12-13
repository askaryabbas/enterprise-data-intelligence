class EDIError(Exception):
    """Base exception for EDI application errors."""


class DataLoadError(EDIError):
    """Raised when source data cannot be loaded."""


class DocumentValidationError(EDIError):
    """Raised when a document is invalid."""


class DataSaveError(EDIError):
    """Raised when processed data cannot be saved."""
