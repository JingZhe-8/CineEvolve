class CineEvolveError(Exception):
    """Base error for deterministic CineEvolve failures."""


class ProtocolError(CineEvolveError):
    """The model response or state violates the frozen protocol."""


class StateError(CineEvolveError):
    """The controller state or lineage is inconsistent."""


class InfrastructureError(CineEvolveError):
    """A transport, model service, image tool, or storage operation failed."""
