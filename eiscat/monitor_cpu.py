"""Sample Linux CPU counters for the BELLA replay (monitoring only)."""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_ids", help="128 comma-separated Linux CPU IDs in display order")
    args = parser.parse_args()
    cpus = ["cpu" + str(int(cpu)) for cpu in args.cpu_ids.split(",")]
    if len(set(cpus)) != 128 or len(cpus) != 128:
        parser.error("specify exactly 128 distinct CPUs")

    def read_ticks():
        ticks = {}
        with open("/proc/stat", encoding="ascii") as source:
            for line in source:
                fields = line.split()
                if not fields[0].startswith("cpu"):
                    break
                if fields[0] in cpus:
                    counters = list(map(int, fields[1:9]))
                    ticks[fields[0]] = (sum(counters), sum(counters[3:5]))
        return [ticks[cpu] for cpu in cpus]

    previous = read_ticks()
    while True:
        time.sleep(0.25)
        current = read_ticks()
        busy = [
            1 - (idle - old_idle) / max(1, total - old_total)
            for (total, idle), (old_total, old_idle) in zip(current, previous)
        ]
        print(f"{time.time():.6f}", *(f"{fraction:.3f}" for fraction in busy), flush=True)
        previous = current


if __name__ == "__main__":
    main()
