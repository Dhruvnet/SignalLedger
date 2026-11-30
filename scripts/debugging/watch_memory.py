import sys
import time
import psutil

pid = int(sys.argv[1])
p = psutil.Process(pid)
peak = 0
while True:
    mb = p.memory_info().rss / 1024**2
    peak = max(peak, mb)
    print(f"now {mb:7.0f} MB   peak {peak:7.0f} MB", end="\r")
    time.sleep(0.5)