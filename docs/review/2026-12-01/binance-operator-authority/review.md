# Bind Binance operator commands to the enrolled order controller

An offline test reproduced one opening after `autonomous stop` acknowledged
the request during inference. The command updated the legacy state file
while the gateway still saw a running enrolled controller. The same native
and CLI route now latches that controller before acknowledging Stop. A lost
or replaced enrollment reports failure and leaves the authority files intact.
The Stop receipt identifies the data directory and latched epoch.

Pause and Resume use the same controller. The worker records the enrolled
Pause epoch before inference and checks it through reservation and dispatch.
Pause followed by Resume invalidates the old decision. A decision started
without opening authority also requires fresh inference after it returns.
An inactive enrolled controller still permits the ordinary paper controls.

The worker honors Stop for its retained lease even if a delayed legacy update
shows RUNNING. An owned close remains available under that lease. A dispatch
already holding the submission interlock can finish before Stop commits.
Cross-version profile selection and independent recovery supervision still
need their own acceptance.

The focused suite passed 455 tests with two platform skips and covered 73 of
74 changed application lines. The CLI still matches the native command
contract. The tests use offline fixtures only.

[Verification record](evidence.json)
