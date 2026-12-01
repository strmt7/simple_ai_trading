# Linux worker lifetime after controller exit

Polymarket HTTP, public discovery and the two inference workers use one isolated
Python launcher. On Linux, it registers a parent-death signal before loading the
worker module. It validates the original parent ID on both sides of registration
so that a controller exit during startup also ends the launch.

A loopback regression holds a native HTTP response open, verifies the worker
is alive and kills its original controller. The previous worker survived that
check. The current kernel signal ends it while the response is still open, and
the isolated test driver reaps the child using its original process identity.
The package smoke also invokes the shared launcher from the extracted wheel.

This verifies the direct Linux worker boundary. Descendant containment after
parent death and independent gateway supervision remain release requirements.
[Verification record](evidence.json)
