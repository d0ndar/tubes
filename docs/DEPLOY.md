# Руководство по развёртыванию

## Требования
- Python 3.9+, 8 ГБ ОЗУ, CPU (GPU опционально)
- WSL / Linux / Windows

## Установка
```
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```
## Сборка
```
python run.py build
```

## Проверка
```
python run.py query "Труба бесшовная 89х8 К52"
python run.py eval
```

## Время развёртывания с нуля
~5-8 минут (venv + pip + build).

## Известные проблемы
- HF Hub warning про unauthenticated — игнорируется.