# Polymarket Stop read budget

The pinned CLOB SDK 1.2.1 aggregates authenticated open-order pages inside
`get_open_orders`. The adapter now checks each original page for a row list and
a nonempty cursor before SDK aggregation. It accepts a terminal page within
21 pages, the bound already used for trade and position reads. A repeated
cursor, invalid page or incomplete population blocks reconciliation. The
existing duplicate order-ID check applies across the complete population.
[Pinned SDK client](https://github.com/Polymarket/py-clob-client-v2/blob/1796826db2546e14f63e30626c8ce09d8d68cf29/py_clob_client_v2/client.py)

The initial cancellation discovery and each reconciliation use Stop's
existing monotonic deadline. Signed reads and public positions use the earlier
of that deadline and any local transport or pagination deadline. Stop rejects
late evidence and reports pending with exit code 2. An earlier SDK error keeps
its original type. The scope ends with the phase and the next independent
request receives its regular timeout.

| Source | Lines | Git blob | Reviewed contract |
| --- | ---: | --- | --- |
| `polymarket_live_v2.py` | 64–73, 193–220, 295–321, 380–420, 520–540 | `0aff838483253a4910fd9459edcacb1549ab1bd0` | The SDK signs and aggregates, the adapter checks raw pages and forwards the effective read deadline. |
| `polymarket_live_stop.py` | 39–111 | `b8fdce42c5c60cdbe4ec051d313fa0784cc737dc` | Expired discovery or reconciliation records a pending Stop and preserves the last completed reconciliation. |
| `polymarket_stop_budget.py` | 1–54 | `ac6ba84bfb36d24adaf7a9bcb993c0513790361b` | Scope cleanup restores the previous context on return and error. The installed live implementation manifest binds the helper. |

487 CPU tests passed on Python 3.13 with full coverage of the 101 changed
executable application lines. All 146 targeted tests passed on locked Python
3.11. The tests exercised a complete population at the page bound, repeated
and invalid pages, duplicates, expiring signed order and exact-ID reads, and
late public positions. A late cancellation discovery preserved the existing
live order and sent zero writes. Every venue response was synthetic.

The installed wheel was built and installed offline into a path containing
spaces and a percent sign. The isolated console environment imported the
helper from its own distribution. The pinned SDK received 1.00 seconds for
the first authoritative read and 0.75 seconds remained for positions. A late
empty positions response produced `stop_timeout`. The wheel SHA-256 was
`d4db75e9c34970f5b99764da29c52621ec82642b12d8783d20d02e6e9523f181`.
The focused JUnit SHA-256 was
`056c509e2ecd126b9654e85dd1ef7c80b6b6d86945586a39ff30a5009e092cf9`.

Carry the same cutoff through exact cancellation dispatch and each owned
reduction. Prove a pre-transmission denial and a late acknowledgement with
separate durable outcomes. Pending writes require exact reconciliation.
Requalify the implementation manifest and the supported account and device
profile before using new live authority.
[Implementation guide](../../../RELEASE_IMPLEMENTATION_GUIDE.md#3-complete-independent-execution-safety)
