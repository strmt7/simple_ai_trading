# Binance opening admission across durable Pause and Resume

An ordinary owned opening or an exposure-increasing Spot roundtrip leg now
captures the current lease's Pause epoch before preflight. The gateway checks
the epoch under the existing submission lock before reserving an order, then
checks it at the SDK dispatch boundary. Pause and Resume during preflight
therefore require a fresh call.

Four synthetic cases reproduced stale admission against the previous source.
The tests cover an ordinary owned opening, both first-leg directions, and a
second-leg BUY. They verify the previous journal revision and native request
count after rejection, then exercise a fresh call under the current epoch.
The affected checks also exercise closing authority for a receipt-owned second
SELL while Stop is latched.

Paired loss-policy accounting, complete writer coverage and authenticated
lifecycle qualification remain open. [Verification record](evidence.json)
