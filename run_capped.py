"""Runs a command with a hard memory cap (Windows job object; no admin rights needed).
If the command tries to use more than the cap, its allocation fails and it stops with an error,
instead of pushing the whole PC into heavy paging. All of its child processes are covered too.
Usage:  python run_capped.py <cap in GB> <log file> <command ...>
Example: python ..\\run_capped.py 25 sft_v3_log.txt python sft_train_v2.py sft_train_v3.jsonl ./sft_output_v3"""
import ctypes, datetime, subprocess, sys
from ctypes import wintypes

cap_gb, log_path, cmd = float(sys.argv[1]), sys.argv[2], sys.argv[3:]
if cmd and cmd[0].lower() in ("python", "python.exe"):
    cmd[0] = sys.executable          # use the same Python (the project's venv), not whatever Windows finds first


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                  "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class EXTENDED(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


EXTENDED_LIMIT_INFO, LIMIT_JOB_MEMORY, KILL_ON_JOB_CLOSE = 9, 0x200, 0x2000
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

job = k32.CreateJobObjectW(None, None)
info = EXTENDED()
info.BasicLimitInformation.LimitFlags = LIMIT_JOB_MEMORY | KILL_ON_JOB_CLOSE
info.JobMemoryLimit = int(cap_gb * 1024 ** 3)
capped = bool(job) and bool(k32.SetInformationJobObject(job, EXTENDED_LIMIT_INFO, ctypes.byref(info), ctypes.sizeof(info)))

with open(log_path, "a", encoding="utf-8") as log:
    stamp = lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    log.write(f"\n[run_capped {stamp()}] cap {cap_gb:g} GB | command: {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    if capped and not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
        capped = False
    msg = f"memory cap of {cap_gb:g} GB is ON" if capped else "WARNING: could not set the memory cap; running WITHOUT a cap"
    print(f"[run_capped] {msg} -> output in {log_path}")
    log.write(f"[run_capped] {msg}\n")
    log.flush()
    rc = proc.wait()
    if capped:
        k32.QueryInformationJobObject(job, EXTENDED_LIMIT_INFO, ctypes.byref(info), ctypes.sizeof(info), None)
        peak = f"peak memory {info.PeakJobMemoryUsed / 1024 ** 3:.1f} GB"
    else:
        peak = "peak memory unknown"
    end = f"[run_capped {stamp()}] finished with exit code {rc} | {peak}"
    log.write(end + "\n")
print(end)
sys.exit(rc)
