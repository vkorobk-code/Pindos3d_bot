import asyncio
import json
import logging
import os
import random
import tempfile
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
from aiohttp import web
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
PORT = int(os.getenv("PORT", "10000"))

if not BOT_TOKEN:
    raise SystemExit("Не задан BOT_TOKEN")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
log = logging.getLogger("bot")

POLLINATIONS_BASE = "https://image.pollinations.ai/prompt/{prompt}"
IMAGE_TIMEOUT = 120
MODEL3D_TIMEOUT = 240
HF_SPACE_3D = "stabilityai/TripoSR"

USAGE_FILE = Path("/tmp/usage.json")
DAILY_IMAGE_LIMIT = 100
DAILY_3D_LIMIT = 8
COOLDOWN_SECONDS = 5


class Flow(StatesGroup):
    waiting_prompt = State()
    waiting_decision = State()
    waiting_new_prompt = State()
    generating_3d = State()


router = Router()


# ---------------- Учёт использования ----------------
def _load_usage() -> dict:
    try:
        return json.loads(USAGE_FILE.read_text()) if USAGE_FILE.exists() else {}
    except Exception:
        return {}


def _save_usage(data: dict):
    try:
        USAGE_FILE.write_text(json.dumps(data))
    except Exception:
        pass


def _today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _get_user_stats(user_id: int) -> dict:
    data = _load_usage()
    today = _today_key()
    u = data.get(str(user_id)) or {
        "date": today,
        "images": 0,
        "models": 0,
        "last_request_ts": 0,
    }
    if u.get("date") != today:
        u = {
            "date": today,
            "images": 0,
            "models": 0,
            "last_request_ts": u.get("last_request_ts", 0),
        }
        data[str(user_id)] = u
        _save_usage(data)
    return u


def _bump_user(user_id: int, key: str):
    data = _load_usage()
    u = _get_user_stats(user_id)
    u[key] = u.get(key, 0) + 1
    u["last_request_ts"] = int(time.time())
    data[str(user_id)] = u
    _save_usage(data)


def _seconds_until_reset() -> int:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return int((tomorrow - now).total_seconds())


def _fmt_duration(seconds: int) -> str:
    if seconds < 60:
        return f"{seconds} сек"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m} мин {s} сек"
    h, m = divmod(m, 60)
    return f"{h} ч {m} мин"


# ---------------- Живой таймер ----------------
async def _live_timer(
    status_message: Message,
    base_text: str,
    eta_seconds: int,
    stop_event: asyncio.Event,
):
    start = time.monotonic()
    while not stop_event.is_set():
        elapsed = int(time.monotonic() - start)
        remaining = max(0, eta_seconds - elapsed)
        text = f"{base_text}\n⏱ Прошло: {elapsed} сек"
        if remaining > 0:
            text += f" | Осталось ≈ {remaining} сек"
        else:
            text += " | ⏳ Почти готово…"
        try:
            await status_message.edit_text(text)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            continue


# ---------------- Текст -> изображение ----------------
async def generate_image(prompt: str, max_retries: int = 3) -> bytes:
    models = ["flux", "turbo"]
    last_error = None

    for attempt in range(max_retries):
        for model in models:
            seed = random.randint(0, 1_000_000)
            encoded = urllib.parse.quote(prompt, safe="")
            url = (
                POLLINATIONS_BASE.format(prompt=encoded)
                + f"?width=1024&height=1024&seed={seed}"
                + f"&nologo=true&model={model}"
            )
            timeout = aiohttp.ClientTimeout(total=IMAGE_TIMEOUT)
            headers = {"User-Agent": "Mozilla/5.0 (telegram-3d-bot)"}

            try:
                log.info("Pollinations попытка %s, модель %s", attempt + 1, model)
                async with aiohttp.ClientSession(
                    timeout=timeout, headers=headers
                ) as session:
                    async with session.get(url) as resp:
                        if resp.status >= 500:
                            raise RuntimeError(f"HTTP {resp.status}")
                        resp.raise_for_status()
                        data = await resp.read()

                if data and data[:2] in (b"\xff\xd8", b"\x89P"):
                    return data

                last_error = RuntimeError(f"Модель {model} вернула не картинку")

            except Exception as e:
                last_error = e
                log.warning(
                    "Попытка %s, модель %s: %s", attempt + 1, model, e
                )

        # Пауза перед следующей попыткой: 2, 4, 8 сек
        await asyncio.sleep(2 ** (attempt + 1))

    raise RuntimeError(f"Не удалось сгенерировать изображение: {last_error}")


# ---------------- Изображение -> 3D ----------------
def _image_to_3d_sync(image_path: str) -> str:
    from gradio_client import Client, handle_file

    client = Client(HF_SPACE_3D)
    result = client.predict(
        image=handle_file(image_path),
        api_name="/generate",
    )
    candidates = result if isinstance(result, tuple) else (result,)
    for item in candidates:
        if isinstance(item, str):
            p = Path(item)
            if p.exists() and p.suffix.lower() in {
                ".glb",
                ".gltf",
                ".obj",
                ".stl",
                ".ply",
            }:
                return str(p)
    if isinstance(result, dict):
        for v in result.values():
            if isinstance(v, str) and Path(v).exists():
                return v
    raise RuntimeError(f"HF Space не вернул файл: {result!r}")


async def image_to_3d(image_bytes: bytes, max_retries: int = 2) -> bytes:
    last_error = None
    for attempt in range(max_retries):
        try:
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "input.png"
                src.write_bytes(image_bytes)
                mesh_path = await asyncio.wait_for(
                    asyncio.to_thread(_image_to_3d_sync, str(src)),
                    timeout=MODEL3D_TIMEOUT,
                )
                return Path(mesh_path).read_bytes()
        except Exception as e:
            last_error = e
            log.warning("3D попытка %s: %s", attempt + 1, e)
            if attempt < max_retries - 1:
                await asyncio.sleep(5)

    raise RuntimeError(f"Ошибка 3D-генерации: {last_error}")


# ---------------- Оптимизация сетки ----------------
def optimize_mesh_sync(mesh_bytes: bytes, suffix: str = ".glb") -> dict:
    import trimesh

    report = []
    ok = True

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / ("input" + suffix)
        src.write_bytes(mesh_bytes)

        try:
            scene = trimesh.load(str(src), file_type=suffix.lstrip("."))
            mesh = (
                scene.dump(concatenate=True)
                if isinstance(scene, trimesh.Scene)
                else scene
            )
        except Exception as e:
            return {"ok": False, "report": f"Загрузка: {e}", "stl_path": None}

        report.append(f"Исходно: {len(mesh.faces)} треугольников")

        # Плавающие куски
        try:
            comps = mesh.split(only_watertight=False)
            if len(comps) > 1:
                mx = max(c.area for c in comps)
                keep = [c for c in comps if c.area >= mx * 0.05]
                mesh = trimesh.util.concatenate(keep)
                report.append(f"Удалено кусков: {len(comps) - len(keep)}")
        except Exception as e:
            report.append(f"Куски: {e}")

        # Ремонт
        try:
            trimesh.repair.fill_holes(mesh)
            trimesh.repair.fix_normals(mesh)
            mesh.merge_vertices()
            if len(mesh.faces) > 0:
                mesh.update_faces(mesh.nondegenerate_faces())
                mesh.update_faces(mesh.unique_faces())
            mesh.remove_unreferenced_vertices()
            report.append("Ремонт: выполнен")
        except Exception as e:
            report.append(f"Ремонт: {e}")
            ok = False

        report.append(
            "Водонепроницаемость: "
            + ("✅" if mesh.is_watertight else "⚠️ есть дыры")
        )
        if not mesh.is_watertight:
            ok = False

        # Упрощение
        try:
            target = 20000
            if len(mesh.faces) > target:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=target)
                except TypeError:
                    pct = max(1.0, target / max(1, len(mesh.faces)) * 100)
                    mesh = mesh.simplify_quadric_decimation(percent=pct)
                report.append(f"Упрощение: до {len(mesh.faces)}")
            else:
                report.append("Упрощение: не требуется")
        except Exception as e:
            report.append(f"Упрощение пропущено: {e}")

        # Масштаб
        try:
            ext = mesh.extents
            mx = float(max(ext))
            if mx < 10 or mx > 500:
                mesh.apply_scale(80.0 / mx)
                report.append("Масштаб: приведено к 80 мм")
            else:
                report.append(
                    f"Размер: {ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} мм"
                )
        except Exception as e:
            report.append(f"Масштаб: {e}")

        # На стол
        try:
            mesh.apply_translation([0, 0, -mesh.bounds[0][2]])
            report.append("Ориентация: лежит на Z=0")
        except Exception as e:
            report.append(f"Ориентация: {e}")

        # Тонкие стенки
        try:
            mn = float(min(mesh.extents))
            if mn < 1.2:
                report.append(
                    f"⚠️ Мин. размер {mn:.2f} мм — может не напечататься"
                )
                ok = False
            else:
                report.append(f"Мин. размер: {mn:.2f} мм")
        except Exception:
            pass

        # Экспорт STL
        try:
            out = Path(td) / "optimized.stl"
            mesh.export(str(out), file_type="stl")
            stl_bytes = out.read_bytes()
        except Exception as e:
            return {
                "ok": False,
                "report": "\n".join(report + [f"Экспорт: {e}"]),
                "stl_path": None,
            }

    return {"ok": ok, "report": "\n".join(report), "stl_path": stl_bytes}


# ---------------- Хендлеры ----------------
@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(
        "Привет! Опиши предмет словами — сделаю рендер.\n"
        "Понравится — сгенерирую 3D и оптимизирую под печать.\n\n"
        "Просто пришли описание, например: «небольшая ваза с ребристой поверхностью»."
    )
    await state.set_state(Flow.waiting_prompt)


@router.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer(
        "1) Пришли текст — получишь рендер.\n"
        "2) «Изменить» — новый текст.\n"
        "3) «В 3D» — модель + STL.\n\n"
        "Команды: /start, /stats, /cancel, /help."
    )


@router.message(Command("stats"))
async def cmd_stats(message: Message):
    stats = _get_user_stats(message.from_user.id)
    await message.answer(
        f"📊 Статистика на сегодня:\n"
        f"• Рендеры: {stats.get('images', 0)}/{DAILY_IMAGE_LIMIT}\n"
        f"• 3D-модели: {stats.get('models', 0)}/{DAILY_3D_LIMIT}\n"
        f"• Сброс через: {_fmt_duration(_seconds_until_reset())}"
    )


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, state: FSMContext):
    await state.clear()
    await message.answer("Отменено. Пришли новое описание.")
    await state.set_state(Flow.waiting_prompt)


@router.message(Flow.waiting_prompt, F.text)
async def on_prompt(message: Message, state: FSMContext):
    uid = message.from_user.id
    stats = _get_user_stats(uid)

    since = int(time.time()) - stats.get("last_request_ts", 0)
    if since < COOLDOWN_SECONDS:
        await message.answer(
            f"⏳ Подожди ещё {COOLDOWN_SECONDS - since} сек."
        )
        return

    if stats.get("images", 0) >= DAILY_IMAGE_LIMIT:
        await message.answer(
            f"⚠️ Лимит рендеров исчерпан. Сброс через "
            f"{_fmt_duration(_seconds_until_reset())}."
        )
        return

    prompt = message.text.strip()
    if not prompt:
        await message.answer("Пустое описание.")
        return

    await state.update_data(prompt=prompt)
    status = await message.answer("🎨 Генерирую рендер…")
    stop = asyncio.Event()
    timer = asyncio.create_task(
        _live_timer(status, "🎨 Генерирую рендер…", 40, stop)
    )

    try:
        img = await generate_image(prompt)
    except Exception as e:
        stop.set()
        timer.cancel()
        await status.edit_text(f"❌ Ошибка рендера: {e}")
        return

    stop.set()
    timer.cancel()
    _bump_user(uid, "images")

    await state.update_data(image_bytes=img)
    await state.set_state(Flow.waiting_decision)

    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Нравится, в 3D", callback_data="approve"
                )
            ],
            [
                InlineKeyboardButton(
                    text="✏️ Изменить описание", callback_data="edit"
                )
            ],
        ]
    )

    await status.delete()
    stats = _get_user_stats(uid)
    await message.answer_photo(
        BufferedInputFile(img, filename="render.png"),
        caption=(
            f"Промпт: {prompt}\n"
            f"📊 Рендеров: {stats['images']}/{DAILY_IMAGE_LIMIT}"
        ),
        reply_markup=kb,
    )


@router.callback_query(F.data == "edit")
async def on_edit(cb: CallbackQuery, state: FSMContext):
    await cb.message.edit_reply_markup(reply_markup=None)
    await cb.message.answer("Пришли новое описание.")
    await state.set_state(Flow.waiting_new_prompt)
    await cb.answer()


@router.message(Flow.waiting_new_prompt, F.text)
async def on_new_prompt(message: Message, state: FSMContext):
    await on_prompt(message, state)


@router.callback_query(F.data == "approve")
async def on_approve(cb: CallbackQuery, state: FSMContext):
    uid = cb.from_user.id
    stats = _get_user_stats(uid)

    if stats.get("models", 0) >= DAILY_3D_LIMIT:
        await cb.answer(
            f"⚠️ Лимит 3D исчерпан. Сброс через "
            f"{_fmt_duration(_seconds_until_reset())}.",
            show_alert=True,
        )
        return

    img = (await state.get_data()).get("image_bytes")
    if not img:
        await cb.answer("Рендер не найден.", show_alert=True)
        await state.set_state(Flow.waiting_prompt)
        return

    await cb.message.edit_reply_markup(reply_markup=None)
    status = await cb.message.answer("🧊 Генерирую 3D…")
    await state.set_state(Flow.generating_3d)
    await cb.answer()

    stop = asyncio.Event()
    timer = asyncio.create_task(
        _live_timer(status, "🧊 Генерирую 3D…", 90, stop)
    )

    try:
        glb = await image_to_3d(img)
    except Exception as e:
        stop.set()
        timer.cancel()
        await status.edit_text(f"❌ Ошибка 3D: {e}")
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="🔁 Повторить", callback_data="approve"
                    ),
                    InlineKeyboardButton(
                        text="✏️ Изменить", callback_data="edit"
                    ),
                ]
            ]
        )
        await cb.message.answer("Что дальше?", reply_markup=kb)
        await state.set_state(Flow.waiting_decision)
        return

    stop.set()
    timer.cancel()
    _bump_user(uid, "models")

    await status.delete()
    await cb.message.answer_document(
        BufferedInputFile(glb, filename="model.glb"),
        caption="GLB — сырая модель.",
    )

    opt_status = await cb.message.answer("🔧 Оптимизирую под печать…")
    try:
        opt = await asyncio.to_thread(optimize_mesh_sync, glb, ".glb")
    except Exception as e:
        await opt_status.edit_text(f"❌ Ошибка оптимизации: {e}")
        await state.set_state(Flow.waiting_prompt)
        return

    stats = _get_user_stats(uid)
    if opt.get("stl_path"):
        await opt_status.edit_text("✅ Готово:\n\n" + opt["report"])
        await cb.message.answer_document(
            BufferedInputFile(
                opt["stl_path"], filename="model_optimized.stl"
            ),
            caption=(
                "STL для слайсера.\n"
                f"📊 3D сегодня: {stats['models']}/{DAILY_3D_LIMIT}"
            ),
        )
    else:
        await opt_status.edit_text("⚠️ Замечания:\n\n" + opt["report"])

    await cb.message.answer("Пришли новое описание.")
    await state.set_state(Flow.waiting_prompt)


@router.message(Flow.generating_3d, F.text)
async def on_busy(message: Message):
    await message.answer("⏳ Ещё генерирую, подожди…")


# ---------------- Запуск ----------------
async def main():
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(router)

    polling_task = asyncio.create_task(dp.start_polling(bot))

    app = web.Application()
    app.router.add_get("/", lambda r: web.Response(text="OK"))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    log.info("Bot + health server started on port %s", PORT)

    try:
        await polling_task
    finally:
        await runner.cleanup()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
