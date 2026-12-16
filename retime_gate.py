# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Quiet-machine gate and condition snapshots for run_retime.sh (stdlib only; never kills or modifies processes).
  retime_gate.py check [--wait] [--max-wait-s 1800] [--retry-s 60] [--sample-s 20]   # exit 0 = quiet, 1 = not quiet / gave up
  retime_gate.py snapshot LABEL   # time, load, memory, thermal state, power source, 5 busiest processes
Passes only if nothing listens on :8000, no Chrome/Telegram/`claude` runs, 1-min load < 3.0 and no non-system process uses > 25 % CPU (Hermes apps and system processes are only recorded).
"""
import argparse, os, re, socket, subprocess, sys, time

LOAD_MAX = 3.0  # idle load on this Mac sits ~2.2-2.5
CPU_MAX = 25.0
PORT = 8000
ALLOW_LABELS = ("com.hermes.", "ai.hermes.", "local.hermes", "application.com.nousresearch.hermes")
SYSTEM_PREFIXES = ("/System/", "/usr/", "/bin/", "/sbin/", "/Library/Apple/", "/private/var/db/")
ME = os.getuid()


def sh(cmd, timeout=120):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:                                    # a missing tool must not crash the gate
        return f"<{cmd[0]} failed: {e}>"


def ts():
    return time.strftime("%F %T")


def ps_table():
    procs = {}
    for line in sh(["ps", "-axo", "pid=,ppid=,uid=,command="]).splitlines():
        m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$", line)
        if m:
            procs[int(m[1])] = dict(pid=int(m[1]), ppid=int(m[2]), uid=int(m[3]), cmd=m[4])
    return procs


def descendants(procs, roots):
    out, todo = set(roots), list(roots)
    kids = {}
    for p in procs.values():
        kids.setdefault(p["ppid"], []).append(p["pid"])
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out.add(c); todo.append(c)
    return out


def ancestors(procs, pid):
    out = set()
    while pid in procs and pid not in out:
        out.add(pid); pid = procs[pid]["ppid"]
    return out | {pid}


def hermes_pids(procs):
    roots = set()
    for line in sh(["launchctl", "list"]).splitlines()[1:]:
        f = line.split("\t")
        if len(f) == 3 and f[0].isdigit() and f[2].startswith(ALLOW_LABELS):
            roots.add(int(f[0]))
    by_name = {p["pid"] for p in procs.values() if re.search(r"hermes", p["cmd"], re.I)}
    return descendants(procs, roots | by_name)


def is_system(p):
    c = p["cmd"]
    return p["uid"] == 0 or p["uid"] < 500 or c.startswith(SYSTEM_PREFIXES) or c.split(" ")[0] == "kernel_task"


def banned(p):
    c = p["cmd"]; toks = c.split()
    exe = os.path.basename(toks[0]) if toks else ""
    if re.search(r"/Google Chrome[^/]*\.app/", c) or c.startswith("Google Chrome"):
        return "Google Chrome"
    if re.search(r"/Telegram\.app/", c) or exe == "Telegram":
        return "Telegram"
    if exe in ("claude", "claude-code") or (exe in ("node", "bun") and len(toks) > 1
                                            and ("claude-code" in toks[1] or os.path.basename(toks[1]) == "claude")):
        return "claude (CLI)"
    return None


def listeners():
    out = []
    for line in sh(["lsof", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN"]).splitlines()[1:]:
        f = line.split()
        if len(f) >= 2:
            out.append(f"{f[0]} pid {f[1]}")
    if not out:                      # lsof only sees processes of this user; also try to connect
        for fam, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            s = socket.socket(fam, socket.SOCK_STREAM); s.settimeout(1.0)
            try:
                if s.connect_ex((addr, PORT)) == 0:
                    out.append(f"something accepts connections on [{addr}]:{PORT} (owner not visible)")
            except OSError:
                pass
            finally:
                s.close()
    return out


def load1():
    m = re.search(r"([\d.]+)\s+([\d.]+)\s+([\d.]+)", sh(["sysctl", "-n", "vm.loadavg"]))
    return (float(m[1]), float(m[2]), float(m[3])) if m else (float("nan"),) * 3


def cpu_sample(seconds):
    """Per-process %CPU over `seconds` (second `top` sample); returns [(pid, cpu, name)]."""
    out = sh(["top", "-l", "2", "-s", str(int(seconds)), "-n", "60", "-o", "cpu", "-stats", "pid,cpu,command"],
             timeout=int(seconds) + 90)
    blocks = out.split("PID")
    rows = []
    for line in blocks[-1].splitlines()[1:]:
        m = re.match(r"\s*(\d+)\s+([\d.]+)\s+(.*)$", line)
        if m:
            rows.append((int(m[1]), float(m[2]), m[3].strip()))
    return rows


def check(sample_s):
    rep, bad = [], []
    procs = ps_table()
    me = ancestors(procs, os.getpid()) | descendants(procs, {os.getpid()})
    ls = listeners()
    rep.append(f"port :{PORT}: " + ("free" if not ls else "LISTENING " + "; ".join(ls)))
    bad += [f"TCP :{PORT} in use: {x}" for x in ls]
    found = {}
    for p in procs.values():
        b = banned(p)
        if b:
            found.setdefault(b, []).append(p["pid"])
    for b in ("Google Chrome", "Telegram", "claude (CLI)"):
        rep.append(f"{b}: " + ("not running" if b not in found else f"RUNNING ({len(found[b])} processes, pids {found[b][:6]}{'...' if len(found[b]) > 6 else ''})"))
        if b in found:
            bad.append(f"{b} is running ({len(found[b])} processes)")
    l1, l5, l15 = load1()
    rep.append(f"load averages {l1:.2f} {l5:.2f} {l15:.2f} (1-min limit {LOAD_MAX})")
    if not l1 < LOAD_MAX:
        bad.append(f"1-min load average {l1:.2f} >= {LOAD_MAX}")
    rows = cpu_sample(sample_s)
    procs = ps_table() or procs
    hset = hermes_pids(procs)
    hcpu, hroll = 0.0, {}
    top_other = []
    for pid, cpu, name in rows:
        p = procs.get(pid)
        cmd = p["cmd"] if p else name
        if pid in me or name.startswith("top"):
            continue
        if pid in hset or re.search(r"hermes", cmd, re.I):
            hcpu += cpu
            key = (os.path.basename(cmd.split(" --")[0]) if ".app/" in cmd else os.path.basename(cmd.split()[0]))[:30]
            hroll[key] = hroll.get(key, 0.0) + cpu
            continue
        if "/Terminal.app/" in cmd or (p and is_system(p)) or (not p and name in ("kernel_task",)):
            continue
        top_other.append((cpu, pid, cmd[:110]))
        if cpu > CPU_MAX:
            bad.append(f"process pid {pid} used {cpu:.0f}% CPU over {sample_s:.0f}s: {cmd[:110]}")
    rep.append(f"Hermes (allowed, not blocking): {hcpu:.1f}% CPU total over {sample_s:.0f}s"
               + (" [" + ", ".join(f"{k} {v:.1f}" for k, v in sorted(hroll.items(), key=lambda kv: -kv[1])[:4]) + "]" if hroll else ""))
    top_other.sort(reverse=True)
    rep.append("busiest non-system, non-Hermes processes: "
               + ("; ".join(f"{c:.1f}% pid {pid} {cmd[:60]}" for c, pid, cmd in top_other[:4]) or "none"))
    return not bad, rep, bad


def short(cmd):
    cmd = cmd.splitlines()[0] if cmd else cmd
    head = cmd.split(" --")[0] if ".app/" in cmd else cmd.split()[0] if cmd.split() else cmd
    return os.path.basename(head)[:36]


def snapshot(label):
    print(f"---- {ts()}  {label}")
    print("uptime: " + sh(["uptime"]).strip())
    mp = sh(["memory_pressure", "-Q"])
    m = re.search(r"free percentage:\s*(\d+)%", mp)
    print("memory free %: " + (m[1] if m else mp.strip()[:80]))
    print("pmset -g therm: " + " | ".join(l.strip() for l in sh(["pmset", "-g", "therm"]).splitlines() if l.strip()))
    batt = sh(["pmset", "-g", "batt"]).splitlines()
    print("power: " + " | ".join(l.strip() for l in batt[:2]))
    rows = [r for r in cpu_sample(2) if not r[2].startswith("top")][:5]
    procs = ps_table()
    print("top5 CPU (2 s sample): " + "; ".join(f"{c:.1f}% {short(procs[pid]['cmd'] if pid in procs else n)}"
                                              for pid, c, n in rows))
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--wait", action="store_true")
    c.add_argument("--max-wait-s", type=float, default=1800)
    c.add_argument("--retry-s", type=float, default=60)
    c.add_argument("--sample-s", type=float, default=20)
    c.add_argument("--tag", default="")
    s = sub.add_parser("snapshot"); s.add_argument("label")
    a = ap.parse_args()
    if a.cmd == "snapshot":
        snapshot(a.label); return 0
    t_end = time.time() + a.max_wait_s
    n = 0
    while True:
        n += 1
        quiet, rep, bad = check(a.sample_s)
        print(f"[{ts()}] GATE check #{n} {a.tag}: " + ("QUIET" if quiet else "NOT QUIET"))
        for r in rep:
            print("   " + r)
        for b in bad:
            print("   OFFENDER: " + b)
        sys.stdout.flush()
        if quiet:
            return 0
        if not a.wait:
            return 1
        if time.time() + a.retry_s > t_end:
            print(f"[{ts()}] GATE ABORT: machine not quiet after {a.max_wait_s/60:.0f} min. Offenders in the last check:")
            for b in bad:
                print("   - " + b)
            print("   Quit those apps (or wait for the load average to fall) and start `bash run_retime.sh` again; "
                  "finished runs are skipped.")
            return 1
        print(f"   waiting {a.retry_s:.0f} s, then re-checking (gives up in {(t_end - time.time())/60:.0f} min)")
        sys.stdout.flush()
        time.sleep(a.retry_s)


if __name__ == "__main__":
    sys.exit(main())
