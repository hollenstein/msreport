class MsreportError(Exception): ...


class ReaderInputError(MsreportError, ValueError):
    """Raised when result files or their content don't match what a reader expects."""


class MissingColumnsError(ReaderInputError, KeyError):
    """Raised when a result table lacks columns that are needed to import it."""

    # KeyError shows the repr of the message, which would print line breaks as "\n".
    __str__ = Exception.__str__


class NotFittedError(ValueError, AttributeError):
    """Exception class to raise if Normalizer is used before fitting."""


class ProteinsNotInFastaWarning(UserWarning):
    """Warning raised when queried proteins are absent from a FASTA file."""


class OptionalDependencyError(ImportError):
    """Raised when an optional dependency is required but not installed."""
