# Report incomplete account snapshots as failures

The Spot account endpoint returns balance rows. USD-M Account Information V2
returns wallet assets and positions. The account overview previously treated
missing arrays as empty and could report zero observed balances. Seven offline
cases reproduced incomplete reporting or a retained one-shot HTTP session.
[Binance Spot account information](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/account-endpoints#account-information-user_data)
[Binance USD-M Account Information V2](https://developers.binance.com/docs/derivatives/usds-margined-futures/account/rest-api/Account-Information-V2)

The overview uses the same quantity and identity checks as reconciliation.
USD-M wallet validation checks unique asset identities and the displayed
amounts. Incomplete evidence returns a failure with its reason and retains
the available row details. Account overview and reconciliation close their
one-shot sessions after fetching the response.

The combined CLI, account, reconciliation and terminal suite passed 403 tests
and covered 122 of 124 changed lines across both connection and account
diagnostic changes. The focused selection passed 21 tests on locked Python
3.11. [Verification record](evidence.json)
