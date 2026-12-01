# Foundation worker startup and input limits

The foundation supervisor identifies its original controller when it starts the
worker. The worker installs the shared Linux parent-death guard before loading
the model. It also bounds the initial read of each request line and retains the
existing UTF-8 byte limit. A stream without a newline can no longer force an
unbounded read by this parser.

Three regressions failed against the previous source and passed with the repair.
The affected Linux suite passed 71 tests with five Windows-only skips and covered
all five changed executable lines. This run used synthetic workers and models.
[Worker source](../../../../src/simple_ai_trading/foundation_worker.py)
