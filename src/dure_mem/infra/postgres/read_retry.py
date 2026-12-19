"""When a read runs again after a failure. The rule is kept apart from the wrapper that runs the read, so a store
that runs its transactions another way (async, for one) applies the same rule with its own wrapper."""

from dure_mem.errors import ConnectionLostError, StoreError

# The first run and one more.
READ_RUNS = 2


def runs_again(failure: StoreError, runs: int) -> bool:
    """Whether a read tried runs times, the last try ending with failure, may be tried once more on a new
    connection.

    Only a lost connection counts: a pool with no free connection, a lock wait or a refused statement would most
    likely fail the same way again. The loss must also be retryable, which the store says only when no write could
    have run on that connection; a write lost during COMMIT may have committed, and running it again could apply it
    twice."""
    return isinstance(failure, ConnectionLostError) and failure.retryable and runs < READ_RUNS
