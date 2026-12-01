# Bound the operator Spot roundtrip recovery read

An ambiguous roundtrip leg previously entered the standard Binance client
retry loop when the order query timed out. A synthetic CLI test observed five
attempts for one request. The standard command now gives the existing owned
recovery reader the stored client order ID, scope and original amount binding.
It makes one order query and reads at most one matching trade page within a
shared 20-second deadline. It uses the client's configured receive window.

The worker closes before the journal records the result against the original
revision. An expired read or incomplete response leaves that revision pending.
Tests use a loopback venue fixture to exercise the exact order and trade page,
the shared deadline and teardown. A separate local test verifies malformed
operation IDs are rejected before creating storage.

The focused suite passed 583 tests with three platform skips and covered all
22 changed application lines.
[Verification record](evidence.json)
