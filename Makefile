PYTHON ?= python3

.PHONY: test t1 f1 f2 f5 all clean

test:
	$(PYTHON) -m unittest discover -s tests -t tests -v

t1: out/t1.tex out/t1_short.tex out/t1_loop.tex

out/t1.tex: data/proc/t1.csv figures/tab_t1.py
	$(PYTHON) figures/tab_t1.py

# written by the same run as out/t1.tex, so normally already newer than it;
# the rules fire only when a piece is missing or stale
out/t1_short.tex: out/t1.tex
	$(PYTHON) figures/tab_t1.py

out/t1_loop.tex: out/t1.tex
	$(PYTHON) figures/tab_t1.py

data/proc/t1.csv: scripts/run_s1.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s1.py

f1: out/f1.pdf

out/f1.pdf: data/proc/f1.csv figures/fig_f1.py
	$(PYTHON) figures/fig_f1.py

data/proc/f1.csv: scripts/run_s2.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s2.py

f2: out/f2.pdf

out/f2.pdf: data/proc/f2.csv figures/fig_f2.py
	$(PYTHON) figures/fig_f2.py

data/proc/f2.csv: scripts/run_s3.py src/lqw.py src/attract.py
	$(PYTHON) scripts/run_s3.py

f5: out/f5.pdf

out/f5.pdf: data/proc/f5.csv data/proc/f5_lines.csv figures/fig_f5.py
	$(PYTHON) figures/fig_f5.py

# the 32 S3 runs at p_loop = 0 that run_s6.py averages
data/proc/f5.csv: scripts/run_s6.py src/lqw.py src/attract.py $(wildcard data/raw/s3/ploop0_r*.npz)
	$(PYTHON) scripts/run_s6.py

# written by the same run as data/proc/f5.csv, so normally already newer than it;
# the rule fires only when the reference levels are missing or stale
data/proc/f5_lines.csv: data/proc/f5.csv
	$(PYTHON) scripts/run_s6.py

all: t1 f1 f2 f5

clean:
	rm -rf out/* __pycache__ src/__pycache__ tests/__pycache__ figures/__pycache__ scripts/__pycache__
