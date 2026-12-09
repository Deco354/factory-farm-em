"""up.sh's "still billing" warning, from billing_traps in scripts/vast/common.sh.

Each case runs bash with the real traps and, where it says so, sends SIGINT to the whole
process group the way a terminal's Ctrl-C does. Offline: nothing here calls Vast.
"""

import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

VAST = Path(__file__).resolve().parents[1] / "scripts" / "vast"
WARNING = "THE VAST BOX IS STILL RUNNING AND BILLING: instance 54453954"

# The two ways up.sh waits: a builtin `read` from a process substitution (the poll for
# `running`, where the warning was first found missing) and a command substitution.
# A process substitution runs in the background, and bash makes background commands
# ignore SIGINT, so its waiter outlives the script by a few seconds. (In up.sh the
# leftover is a `vastai` poll that finishes by itself.) So the test waits for bash to
# exit and reads stderr from a file, rather than waiting for the pipes to close.
WAITS = {
    "read-from-process-substitution": "read -r a b < <(wait_a_while) || true",
    "command-substitution": "x=$(wait_a_while)",
}
# The slow command each wait runs (a `vastai` poll in up.sh): the Python running these
# tests, which says "waiting" on fd 3, the test's pipe, once it runs, then sleeps 5 s. A
# Ctrl-C that lands while the command is still starting can miss it, and bash then waits
# the whole 5 s. The waiter's own line is the sign it has started, with no process list
# to read (pgrep can't read one inside a sandbox).
ANNOUNCE_AND_WAIT = "import os, time; os.write(3, b'waiting\\n'); time.sleep(5)"
WAITER = (
    f"wait_a_while() {{ exec {shlex.quote(sys.executable)} -I -S -c "
    f"{shlex.quote(ANNOUNCE_AND_WAIT)}; }}"
)


def run(body: str, *, rented: bool = True, interrupt: bool = False, dph: str = "?"):
    script = (
        f'. "{VAST / "common.sh"}"\n'
        f"ID={'54453954' if rented else ''}\n"
        f"DPH={dph}\n"
        "billing_traps\n"
        "exec 3>&1\n"
        f"{WAITER}\n"
        "echo ready\n"
        f"{body}\n"
    )
    with tempfile.TemporaryFile("w+") as err_file:
        p = subprocess.Popen(
            ["/bin/bash", "-c", "set -euo pipefail\n" + script],
            stdout=subprocess.PIPE,
            stderr=err_file,
            text=True,
            start_new_session=True,
            # A parent that ignores SIGINT would make bash ignore it too, untrappably.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        assert p.stdout.readline().strip() == "ready"  # traps are installed from here on
        if interrupt:
            # Signal only once the wait's command runs, as when a person presses Ctrl-C.
            assert p.stdout.readline().strip() == "waiting"
            os.killpg(p.pid, signal.SIGINT)
        rc = p.wait(timeout=30)
        p.stdout.close()
        err_file.seek(0)
        return rc, err_file.read()


@pytest.mark.parametrize("wait", WAITS.values(), ids=WAITS.keys())
def test_ctrl_c_after_renting_warns_that_the_box_is_still_billing(wait):
    # Regression: with only an EXIT trap, Ctrl-C reached it with $? = 0 and no warning.
    rc, err = run(wait, interrupt=True)
    assert rc == 130
    assert WARNING in err


def test_failure_after_renting_warns():
    rc, err = run("false")
    assert rc == 1
    assert WARNING in err


def test_ctrl_c_before_renting_says_nothing():
    rc, err = run(WAITS["read-from-process-substitution"], rented=False, interrupt=True)
    assert rc == 130
    assert "STILL RUNNING" not in err


def test_success_says_nothing():
    rc, err = run("true")
    assert rc == 0
    assert "STILL RUNNING" not in err


def test_banner_shows_the_price_once_known_and_how_to_resume_or_destroy():
    rc, err = run("false", dph="1.167")
    assert f"{WARNING} at $1.167/hr" in err
    assert "scripts/vast/up.sh" in err and "scripts/vast/down.sh" in err
    assert "\x1b[" not in err  # stderr is a file here, not a terminal: no colour codes


def test_banner_leaves_out_an_unknown_price():
    rc, err = run("false", dph="?")
    assert f"{WARNING}\n" in err


def test_up_sh_installs_the_billing_traps():
    text = (VAST / "up.sh").read_text()
    assert "\nbilling_traps" in text
    assert "trap on_exit EXIT" not in text
