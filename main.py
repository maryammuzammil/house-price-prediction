"""
main.py
=======

Usage:
    python main.py scrape          # run live Zameen scraper
    python main.py synth           # generate synthetic dataset (fallback)
    python main.py train           # preprocess + train all 6 models
    python main.py dashboard       # launch Streamlit app
    python main.py all             # synth + train + dashboard

"""

import os
import subprocess
import sys

USAGE = """\
Usage: python main.py <command>

Commands:
  scrape     Run the live Zameen.com scraper
  synth      Generate a synthetic dataset (fallback if scraper is blocked)
  train      Train all 6 regression models on data/zameen_islamabad.csv
  dashboard  Launch the Streamlit dashboard
  all        synth -> train -> dashboard
"""


def run(cmd):
    print(f"\n$ {' '.join(cmd)}\n")
    return subprocess.call(cmd)


def main():
    if len(sys.argv) < 2:
        print(USAGE)
        sys.exit(1)

    cmd = sys.argv[1].lower()
    py = sys.executable

    if cmd == "scrape":
        run([py, "scraper/zameen_scraper.py"] + sys.argv[2:])
    elif cmd == "synth":
        run([py, "scraper/synthetic_generator.py"] + sys.argv[2:])
    elif cmd == "train":
        run([py, "src/train_models.py"])
    elif cmd == "dashboard":
        run(["streamlit", "run", "dashboard.py"])
    elif cmd == "all":
        if run([py, "scraper/synthetic_generator.py"]) != 0:
            sys.exit(1)
        if run([py, "src/train_models.py"]) != 0:
            sys.exit(1)
        run(["streamlit", "run", "dashboard.py"])
    else:
        print(f"Unknown command: {cmd}\n")
        print(USAGE)
        sys.exit(1)


if __name__ == "__main__":
    main()
