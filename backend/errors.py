"""Exception types shared across the transcription pipeline."""


class TranscriptionError(RuntimeError):
    """A transcription step failed with a message that is safe to show the user."""
