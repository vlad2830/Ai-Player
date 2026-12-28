# Imitation Platform

Локальная платформа для обучения нейросети повторять ваши действия за компьютером по записи экрана, движений мыши и клавиатуры (imitation learning / behavior cloning).

## Назначение и ограничения

Приложение предназначено **только** для:
- ваших собственных программ;
- офлайн-игр и тестовых окружений;
- автоматизации с разрешения владельца системы.

Не реализуется и не должно использоваться для: обхода античита, скрытного запуска, инъекций в процессы, чтения памяти игр, поиска уязвимостей, автоматизации сетевых игр с нарушением правил. Используется только обычный захват экрана (mss) и системные события ввода (pynput).

По умолчанию воспроизведение работает в режиме **dry-run**: действия только показываются в журнале, в систему ничего не отправляется.

## Требования

- Windows 10/11, NVIDIA GPU (проверено на RTX 5070).
- Python 3.11 или новее (`https://www.python.org/downloads/`, при установке отметьте «Add python.exe to PATH»).

## Установка

```powershell
cd C:\Users\<ИМЯ>\Desktop\ai-gamer
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PyTorch с CUDA

Установите сборку PyTorch с CUDA отдельно (версия CUDA зависит от драйвера; для RTX 50xx нужна сборка cu128 или новее):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Точную команду для вашей версии можно взять на `https://pytorch.org` (Windows / pip / CUDA).

## Проверка системы

```powershell
.\.venv\Scripts\python.exe -m app.main system-check
```

Ожидаемый результат: `OK` для Python, PyTorch, CUDA/GPU, захвата экрана и событий ввода.

## Тесты

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Тесты не управляют реальной мышью и клавиатурой.

## Команды CLI

```powershell
.\.venv\Scripts\python.exe -m app.main --help
.\.venv\Scripts\python.exe -m app.main list-projects
```

Команды `record`, `prepare`, `train`, `evaluate`, `run` появятся в следующих фазах. Сейчас они сообщают, что ещё не реализованы.

## Конфигурация

Настройки находятся в `configs/default.yaml`: FPS захвата (по умолчанию 15), размер изображения, параметры модели, обучения и инференса. Значения проверяются при загрузке; при ошибке программа покажет, какой параметр неверен.

## Структура

- `app/config.py`, `app/config_io.py` — конфигурация.
- `app/database.py` — SQLite-каталог (`data/catalog.sqlite3`).
- `app/logging_setup.py` — логи в `logs/app.log`.
- `app/utils/system_check.py` — диагностика.
- `tests/` — pytest.

## Частые проблемы

- **`No module named 'torch'`** — PyTorch не установлен в `.venv`; см. раздел про CUDA.
- **`py` не найден** — установите Python 3.11 с launcher или используйте полный путь к `python.exe`.
- **Предупреждение `mss`** — в проекте используется `mss.MSS`, устаревший вызов исправлен.
- **Русский текст выглядит искажённым в консоли** — смените кодировку: `chcp 65001`.
