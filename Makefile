PY := ./.venv/bin/python
PIP := ./.venv/bin/pip

.PHONY: venv install sync ask run stats test lint deploy clean

venv:
	python3 -m venv .venv && $(PIP) install -q --upgrade pip

install: venv
	$(PIP) install -q -e ".[dev]"

sync:
	sso-login lark exec -- $(PY) -m feishu_bot sync

embed:
	$(PY) -m feishu_bot embed

ask:
	@test -n "$(Q)" || (echo '用法: make ask Q="问题"'; exit 1)
	$(PY) -m feishu_bot ask "$(Q)"

run:
	$(PY) -m feishu_bot run

stats:
	$(PY) -m feishu_bot stats

test:
	$(PY) -m pytest

lint:
	./.venv/bin/ruff check src tests

deploy:
	./deploy/install.sh

clean:
	rm -rf data .pytest_cache **/__pycache__
