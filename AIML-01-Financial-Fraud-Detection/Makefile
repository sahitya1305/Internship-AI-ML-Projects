PY ?= python
setup:      ; $(PY) run.py setup
run:        ; $(PY) run.py
api:        ; $(PY) run.py api
dashboard:  ; $(PY) run.py dashboard
test:       ; $(PY) -m pytest -q
train:      ; $(PY) -m src.training.train
data:       ; $(PY) -m src.data.generate
eda:        ; $(PY) scripts/run_eda.py
benchmark:  ; $(PY) scripts/benchmark.py
reset:      ; $(PY) run.py reset
docker-up:  ; docker compose up --build
