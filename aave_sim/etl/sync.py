"""Отказоустойчивая инкрементальная докачка сырых данных Aave v3 Core через HyperSync."""

import asyncio
import logging
import os
import shutil
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

import hypersync
from dotenv import load_dotenv

from ..paths import ENV_FILE
from .sources import (API, HISTORY_END, HYPERSYNC_URL, PART_SIZE, api_parts, fetch, verify_part)

FINALITY_BLOCKS = 64        # ~13 мин (2 финализированные эпохи Ethereum)
DEFAULT_CHUNK   = 50_000    # ~7 дней на чанк, чтобы при отключении питания терялся минимум работы
MIN_NEW_BLOCKS  = 300       # ~1 час; не плодим мелкие директории при частых перезагрузках
MAX_RETRIES     = 5         # повторы при временном отсутствии сети после запуска ПК
RETRY_DELAYS    = (10, 20, 40, 60)


# Неблокирующий файловый замок защищает от наложения запусков и сам освобождается после сбоя питания.
@contextmanager
def exclusive_lock(lock_path):
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError(f"Синхронизация уже запущена ({lock_path})") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise BlockingIOError(f"Синхронизация уже запущена ({lock_path})") from exc
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        handle.close()


# Удаляем временные папки .fetch-*, оставшиеся после аварийного выключения ПК.
def cleanup_incomplete(api_dir=API):
    removed = []
    if not api_dir.exists():
        return removed
    for entry in sorted(api_dir.glob(".fetch-*")):
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=False)
            removed.append(entry)
    return removed


# Проверяем непрерывность сохранённых выгрузок от HISTORY_END и возвращаем следующий блок.
def verified_cursor():
    cursor = HISTORY_END
    for lo, hi, directory, meta in sorted(api_parts()):
        verify_part(directory, meta)
        if hi <= cursor:
            continue
        if lo > cursor:
            raise ValueError(f"Разрыв между блоком {cursor} и сохранённой выгрузкой [{lo}, {hi})")
        cursor = hi
    return cursor


# Читаем актуальную высоту Ethereum mainnet из HyperSync.
async def current_height():
    load_dotenv(ENV_FILE)
    token = os.environ.get("ENVIO_API_TOKEN")
    if not token:
        raise ValueError("Задай ENVIO_API_TOKEN в окружении или в Код/.env")
    client = hypersync.HypersyncClient(hypersync.ClientConfig(
        url=HYPERSYNC_URL, api_token=token,
        http_req_timeout_millis=15_000, max_num_retries=2,
    ))
    chain_id = await client.get_chain_id()
    if chain_id != 1:
        raise ValueError(f"Неожиданный chain_id от HyperSync: {chain_id}")
    return await client.get_height()


# Выполняем сетевой шаг с повторами, чтобы пережить задержку поднятия сети после загрузки ПК.
async def with_retries(coro_factory, logger, label, max_retries=MAX_RETRIES, delays=None):
    schedule = RETRY_DELAYS if delays is None else delays
    for attempt in range(1, max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            message = str(exc)
            # Ошибки авторизации/истёкшего токена бессмысленно повторять без обновления .env.
            if "401" in message or "403" in message:
                logger.error("%s: ошибка доступа (%s) — обнови ENVIO_API_TOKEN в .env", label, message)
                raise
            if attempt >= max_retries:
                raise
            wait = schedule[min(attempt - 1, len(schedule) - 1)]
            logger.warning("%s: попытка %d/%d не удалась (%s); повтор через %d с",
                           label, attempt, max_retries, exc, wait)
            await asyncio.sleep(wait)


# Настраиваем вывод в консоль и в ротируемый лог-файл с корректным закрытием прежних обработчиков.
def build_logger(log_file=None):
    logger = logging.getLogger("aave_sim.etl.sync")
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    return logger


# Главный цикл инкрементальной докачки: чистим хвосты сбоев, качаем чанками до финализированной высоты.
async def sync_latest(*, chunk_size=DEFAULT_CHUNK, finality_blocks=FINALITY_BLOCKS,
                      min_blocks=MIN_NEW_BLOCKS, max_chunks=None, log_file=None,
                      api_dir=API, lock_path=None):
    if not 1 <= chunk_size <= PART_SIZE:
        raise ValueError(f"chunk_size должен быть в [1, {PART_SIZE}]")
    if finality_blocks < 1:
        raise ValueError("finality_blocks должен быть >= 1")
    logger    = build_logger(log_file)
    lock_file = Path(lock_path) if lock_path is not None else api_dir / ".sync.lock"
    try:
        with exclusive_lock(lock_file):
            cleaned = cleanup_incomplete(api_dir)
            if cleaned:
                logger.info("Удалены незавершённые временные каталоги после сбоя: %s",
                            [p.name for p in cleaned])
            cursor = verified_cursor()
            height = await with_retries(current_height, logger, "Запрос высоты HyperSync")
            target = height - finality_blocks
            gap    = target - cursor
            logger.info("Курсор: %d, высота сети: %d, цель (минус %d): %d, новых блоков: %d",
                        cursor, height, finality_blocks, target, max(gap, 0))
            if gap < min_blocks:
                logger.info("Новых финализированных блоков (%d) меньше порога %d — пропускаем.",
                            max(gap, 0), min_blocks)
                return []
            fetched = []
            while cursor < target:
                if max_chunks is not None and len(fetched) >= max_chunks:
                    logger.info("Достигнут лимит чанков за запуск (%d), остановимся на блоке %d.",
                                max_chunks, cursor)
                    break
                end = min(cursor + chunk_size, target)
                t0  = time.monotonic()
                logger.info("Загружаем диапазон [%d, %d) (%d блоков)...", cursor, end, end - cursor)
                path = await with_retries(lambda s=cursor, e=end: fetch(s, e),
                                          logger, f"fetch [{cursor}, {end})")
                logger.info("Готово: %s за %.1f с", path.name, time.monotonic() - t0)
                fetched.append(path)
                cursor = end
            return fetched
    except BlockingIOError as exc:
        logger.info("%s — повторный запуск пропущен.", exc)
        return []
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
