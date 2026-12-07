#!/usr/bin/env python3
"""Golden PTY test for the luatorch REPL.

Runs scripts/repl.sh on a pseudo-terminal and checks that input is highlighted,
expression results print, bracketed paste works and Ctrl-D exits cleanly.
Linux only; invoked by scripts/test.sh when no test name is requested.
"""
import fcntl
import os
import pty
import re
import select
import struct
import sys
import tempfile
import termios
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT = 15.0
ANSI = re.compile(rb"\x1b\[[0-9;?]*[A-Za-z]")


def strip_ansi(text):
    return ANSI.sub(b"", text)


def read_until(fd, needle, timeout=TIMEOUT):
    buffer = b""
    deadline = time.time() + timeout
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(fd, 8192)
            except OSError:
                break
            if not chunk:
                break
            buffer += chunk
            if needle in buffer or needle in strip_ansi(buffer):
                return buffer
    raise AssertionError("REPL did not produce %r; got %r" %
                         (needle, buffer[-400:]))


def drain(fd, quiet=0.25, timeout=5.0):
    """Consume pending output until the pty has been quiet for `quiet`."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], quiet)
        if not ready:
            return
        try:
            chunk = os.read(fd, 8192)
        except OSError:
            return
        if not chunk:
            return


def main():
    home = tempfile.mkdtemp(prefix="luatorch-repl-home-")
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.environ["HOME"] = home
        os.environ["LUA_PATH"] = os.path.join(ROOT, "lua", "?.lua") + ";" + \
            os.path.join(ROOT, "lua", "?", "init.lua") + ";;"
        os.chdir(ROOT)
        os.execv(os.path.join(ROOT, "scripts", "repl.sh"),
                 ["repl.sh", "--no-banner"])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    try:
        read_until(fd, b"> ")
        os.write(fd, b"if fun == nil and plt ~= nil then print('startup-ok') end\r")
        read_until(fd, b"startup-ok", 15.0)
        drain(fd)
        os.write(fd, b"local x = 1 + 2\r")
        typed = read_until(fd, b"\r\n", 15.0)
        if b"\x1b[1;35m" not in typed:
            raise AssertionError("keyword highlighting missing: %r" % typed)
        os.write(fd, b"print('hi')\r")
        read_until(fd, b"hi", 15.0)
        os.write(fd, b"\x1b[200~print('paste')\x1b[201~\r")
        pasted = read_until(fd, b"paste", 15.0)
        if b"\x1b[32m" not in pasted:
            raise AssertionError("string highlighting missing: %r" % pasted)
        os.write(fd, b"{a=1, b={2, 3}, s='hi'}\r")
        notable = read_until(fd, b"b = { 2, 3 }", 15.0)
        if b"38;5;253" not in notable:
            raise AssertionError("table property highlighting missing: %r" % notable)
        if b"table:" in notable:
            raise AssertionError("table representation leaked: %r" % notable)
        os.write(fd, b"a = {a=1, b=2}\r")
        read_until(fd, b"> ", 15.0)
        os.write(fd, b"a\r")
        assigned = read_until(fd, b"b = 2", 15.0)
        if b"table:" in assigned:
            raise AssertionError("assigned table leaked: %r" % assigned)
        os.write(fd, b"fig = plt.figure({width=320, height=200})\r")
        read_until(fd, b"> ", 15.0)
        os.write(fd, b"fig:plot({1,2,3},{4,5,6})\r")
        plotted = read_until(fd, b"> ", 15.0)
        if b"_series" in plotted:
            raise AssertionError("figure internals leaked: %r" % plotted)
        os.write(fd, b"fig\r")
        read_until(fd, b"<luaplotlib Figure 320x200>", 15.0)
        os.write(fd, b"who()\r")
        read_until(fd, b"== User Variables ==", 15.0)
        os.write(fd, b"\x0c")
        read_until(fd, b"who()", 15.0)
        os.write(fd, b"\x03")
        os.write(fd, b"\x04")
        deadline = time.time() + 5.0
        status = None
        while time.time() < deadline:
            done, code = os.waitpid(pid, os.WNOHANG)
            if done:
                status = code
                break
            time.sleep(0.1)
        if status is None:
            raise AssertionError("REPL did not exit on Ctrl-D")
        if os.waitstatus_to_exitcode(status) != 0:
            raise AssertionError("REPL exit status %r" % status)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    print("repl-pty: ok")


if __name__ == "__main__":
    main()
