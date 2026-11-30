# Aborted first attempt, 2026-11-27

Not a measurement. The nine warmups ran on AC power, 13:20–13:56. The Mac was
then unplugged and the lid closed: from about 14:00 to 20:13 it slept on
battery (`pmset -g log`). Pair 1's short case took 821–11,645 s of decode
(0.045–0.642 tok/s), and the medium and long runs after the wake ran on
battery. The run was stopped during pair 1's long/off run. None of these
numbers are quoted. run.sh now refuses to start a run off AC power and holds
an idle-sleep assertion.
