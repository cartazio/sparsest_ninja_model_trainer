#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# ///
"""Proper double-fork daemonizer that closes every inherited non-stdio fd.
Hypothesis: harness 'timeout' reports on launch calls = the setsid child
inheriting harness pipe fds and holding them open forever; the harness waits
for EOF that never comes. This closes everything above stderr and redirects
0/1/2 explicitly, so the tool call can return immediately."""
import os
import sys

if len(sys.argv) < 3:
    raise SystemExit(f"usage: {sys.argv[0]} LOG COMMAND [ARG ...]")

log = sys.argv[1]
cmd = sys.argv[2:]
if os.fork() > 0:
    sys.exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)

# SC_OPEN_MAX covers descriptors above the old hard-coded 512 ceiling. closerange is
# implemented without allocating a Python object per descriptor.
max_fd = int(os.sysconf("SC_OPEN_MAX"))
os.closerange(3, max_fd)
fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
dn = os.open("/dev/null", os.O_RDONLY)
os.dup2(dn, 0)
os.dup2(fd, 1)
os.dup2(fd, 2)
os.execv(cmd[0], cmd)
