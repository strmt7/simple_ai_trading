# Polymarket decision generation at dispatch

The supervisor binds each completed model decision to the generation that
produced it. The gateway checks that generation before preparation, after
journaling, and at the existing HTTP admission point. It also checks again
after a provider's source assertion returns. Pause followed by Resume therefore
revokes old decisions even when the session is running again by dispatch time.
Deterministic owned recovery still uses its existing authority.

Four synthetic regressions reproduced admission of a revoked decision on the
earlier code. They now demonstrate rejection before preparation, during source
validation, after signing, and at the HTTP admission point. The gateway writes
the terminal unsent disposition when a reservation already exists. The valid
decision still reaches the simulated venue.

The Polymarket runtime and worker suite passed 314 tests. The test matrix also
checks the exact SDK versions against the project pins and launches the
runtime-control subprocess with the selected project interpreter.
[Verification record](evidence.json)
