# Bind connection validation to the checked settings

The terminal UI could accept a completed validation for settings saved while
the request was in progress. Both background refresh and explicit Connect
reproduced the issue when the key, product or environment changed.

Connection observations now carry a credential state separately from their
display text. The menu and readiness checks use that state. The terminal UI
records a result against the checked credentials, product, environment and
configured endpoint. A copied state keeps its validation and fingerprint
together when rendering action availability.

Each connection check and configuration validation owns and closes its HTTP
session. The regression tests cover successful validation, early returns,
network errors and invalid account response shapes. Seven cases reproduced
the prior issues. The broader CLI and terminal suite passed 338 tests and
covered 86 of 88 changed Python lines. The exact connection selection passed
23 tests on locked Python 3.11. [Verification record](evidence.json)
