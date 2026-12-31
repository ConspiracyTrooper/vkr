"""Проверки отказоустойчивой инкрементальной синхронизации HyperSync."""

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from aave_sim.etl import sources, sync


class SyncTests(unittest.TestCase):
    # Очистка удаляет только брошенные временные каталоги .fetch-* и не трогает готовые чанки.
    def test_cleanup_incomplete(self):
        with TemporaryDirectory() as folder:
            api   = Path(folder)
            stale = api / ".fetch-abc123"
            ready = api / "26371184_26371264"
            stale.mkdir()
            (stale / "partial.parquet").write_bytes(b"x")
            ready.mkdir()
            removed = sync.cleanup_incomplete(api)
            self.assertEqual(removed, [stale])
            self.assertFalse(stale.exists())
            self.assertTrue(ready.exists())

    # Повторный захват того же файла блокировки завершается BlockingIOError без зависания.
    def test_exclusive_lock_blocks_second_holder(self):
        with TemporaryDirectory() as folder:
            lock = Path(folder) / ".sync.lock"
            with sync.exclusive_lock(lock):
                with self.assertRaises(BlockingIOError):
                    with sync.exclusive_lock(lock):
                        pass

    # Докачка идёт чанками до (height - finality), соблюдает порог min_blocks и переживает сбой сети.
    def test_sync_chunking_retries_and_threshold(self):
        with TemporaryDirectory() as folder:
            api   = Path(folder)
            stale = api / ".fetch-old"
            stale.mkdir()
            calls = []

            async def fake_fetch(start, end):
                calls.append((start, end))
                if len(calls) == 1:
                    raise ConnectionError("временный сбой сети")
                return api / f"{start}_{end}"

            # 120 новых финализированных блоков при чанке 50 -> три чанка (50, 50, 20).
            height = sources.HISTORY_END + 120 + 64
            with patch.object(sync, "verified_cursor", return_value=sources.HISTORY_END), \
                    patch.object(sync, "current_height", AsyncMock(return_value=height)), \
                    patch.object(sync, "fetch", side_effect=fake_fetch), \
                    patch.object(sync, "RETRY_DELAYS", (0,)):
                result = asyncio.run(sync.sync_latest(
                    chunk_size=50, finality_blocks=64, min_blocks=10, api_dir=api,
                    log_file=api / "sync.log",
                ))
            self.assertFalse(stale.exists())
            self.assertEqual(len(result), 3)
            self.assertEqual(calls, [
                (sources.HISTORY_END, sources.HISTORY_END + 50),
                (sources.HISTORY_END, sources.HISTORY_END + 50),
                (sources.HISTORY_END + 50, sources.HISTORY_END + 100),
                (sources.HISTORY_END + 100, sources.HISTORY_END + 120),
            ])

            # Если новых блоков меньше min_blocks, fetch не вызывается.
            with patch.object(sync, "verified_cursor", return_value=sources.HISTORY_END), \
                    patch.object(sync, "current_height", AsyncMock(return_value=sources.HISTORY_END + 70)), \
                    patch.object(sync, "fetch", AsyncMock()) as mock_fetch:
                skipped = asyncio.run(sync.sync_latest(
                    chunk_size=50, finality_blocks=64, min_blocks=10, api_dir=api,
                ))
            self.assertEqual(skipped, [])
            mock_fetch.assert_not_called()

    # Подкоманда CLI `sync` корректно разбирает аргументы без требования --out.
    def test_cli_sync_dispatch(self):
        from aave_sim.etl import cli
        with patch("sys.argv", ["etl", "sync", "--chunk-size", "1000", "--max-chunks", "1"]), \
                patch.object(cli, "sync_latest", AsyncMock(return_value=[])) as mock_sync:
            cli.main()
        mock_sync.assert_called_once()
        self.assertEqual(mock_sync.call_args.kwargs["chunk_size"], 1000)
        self.assertEqual(mock_sync.call_args.kwargs["max_chunks"], 1)

    # Ошибка 403 (истёкший токен) останавливает синхронизацию сразу без лишних повторов.
    def test_auth_error_fails_fast(self):
        calls = 0

        async def forbidden():
            nonlocal calls
            calls += 1
            raise RuntimeError("http response status code 403 Forbidden")

        with self.assertRaisesRegex(RuntimeError, "403"):
            asyncio.run(sync.with_retries(forbidden, sync.build_logger(), "test", max_retries=5, delays=(10,)))
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
