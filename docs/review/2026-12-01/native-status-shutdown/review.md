# Bounded Windows status refresh

Native startup and refresh launch backend status commands for the operator
view, the Polymarket state and the API budget. A status child that kept its
output pipe open could hold a worker indefinitely and prevent app shutdown.

The app now starts each background probe inside its own Windows Job Object.
A 15-second deadline covers output and process exit. Closing the window cancels
the refresh and closes the job, which tears down its process tree. The operator
view displays an unavailable state when a probe fails.

The packaged smoke starts a hidden app with a synthetic status backend. One
case requests normal app shutdown while the probe is still active. The other
keeps compute running while a separate status process and its child hang, then
checks both original Windows process handles for exit after the deadline.

The x64 Windows GUI cross-compiled and linked in the cloud. The local release,
workflow, handoff and preview test run reported 70 passes and 27 Windows-only
skips. The packaged smoke runs on hosted Windows in ordinary CI and in manual
beta validation. [Native source](../../../../native/windows/src/main.cpp)
