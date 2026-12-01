# Shared HTTP transport and base recovery installation

Binance exact-order recovery previously failed during HTTP worker startup in an
installation without Polymarket's CLOB SDK. The owned worker now uses HTTPX
directly. Its isolated child shares socket framing with both Polymarket
inference workers. The Polymarket adapter preserves its user agent, dispatch
admission and SDK exception type, including status and fully received error
bodies. Both venues retain the total request deadline and byte limits.

The base package declares the locked HTTPX dependency with HTTP/2 support.
An isolated Linux wheel installation started and reaped the read-only worker
with both Polymarket SDKs absent. A loopback server verified the signed query
encoding and blocked error detail from the default diagnostic. Local fixtures
also exercised the endpoint and method fences, expired requests and incomplete
responses. The Windows candidate smoke now checks worker startup and shutdown
after installing only base dependencies.

Focused Linux verification passed 250 cases, with one Windows resource-counter
skip and coverage of all 156 changed executable lines. Clean-host Windows
candidate and native account qualification remain release gates.
[Verification record](evidence.json)
