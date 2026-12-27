import logging
from functools import partial

from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters
from telegram.request import HTTPXRequest
from telegram_code.cute_mode import CuteBot, cutemode
from telegram_code.group_locations import remove_location_command
from telegram_code.heartbeat import schedule_heartbeat
from telegram_code.daily_forecast import weather_command
from telegram_code.weather_schedule import (
    weather_alerts_command, weather_alerts_callback, schedule_weather,
)
from telegram_code.feedback import FeedbackQueue, handle_feedback
from telegram_code.alert_wakeups import AlertWakeups
from telegram_code.notification_delivery import deliver_notifications
from telegram_code.request_budget import bounded_weather_reply

try:
    from .methods import check_model_queue, check_radar_notifications, handle_actual, handle_location, handle_msg, load_token, start
except ImportError:
    from methods import check_model_queue, check_radar_notifications, handle_actual, handle_location, handle_msg, load_token, start

from telegram_code.conversation_handlers import get_conversation_handler, get_conversation_handler2

logger = logging.getLogger(__name__)


async def on_bot_error(update, context) -> None:
    # Logs full traceback and a compact update payload for debugging.
    logger.exception("Unhandled telegram error: %s", context.error)
    if update is not None:
        logger.error("Update that caused error: %s", update)


def run_bot(model, folder_path, model_ready_queue, norm_stats=None) -> None:
    token = load_token()
    logging.basicConfig(
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        level=logging.INFO,
    )
    # INFO request URLs contain the Telegram bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    wakeups = AlertWakeups(model_ready_queue, partial(
        check_model_queue, model=model, folder_path=folder_path, norm_stats=norm_stats,
        model_ready_queue=model_ready_queue), deliver_notifications)
    app = (
        Application.builder()
        .update_queue(FeedbackQueue())
        .post_init(wakeups.start)
        .post_shutdown(wakeups.stop)
        .bot(CuteBot(token=token, request=HTTPXRequest(
            connect_timeout=30, read_timeout=30, write_timeout=30, pool_timeout=30,
        )))
        .build()
    )
    # Hidden command: registered for typed input only, never added to keyboards/menu.
    app.add_handler(CommandHandler("cutemode", cutemode))
    app.add_handler(CommandHandler("weather", weather_command))
    app.add_handler(CommandHandler("weatheralerts", weather_alerts_command))
    app.add_handler(CallbackQueryHandler(weather_alerts_callback, pattern=r'^weatheralerts:'))
    app.add_handler(MessageHandler(filters.Regex("^Weather updates$"), weather_alerts_command))
    app.add_handler(CallbackQueryHandler(handle_feedback, pattern=r'^rainfb:'))
    app.add_handler(get_conversation_handler(model, folder_path, norm_stats))
    app.add_handler(CommandHandler("removelocation", remove_location_command))

    schedule_heartbeat(app.job_queue)
    schedule_weather(app.job_queue)
    app.job_queue.run_repeating(
        partial(check_radar_notifications, folder_path=folder_path),
        interval=30, first=5, name="radar-observation-alerts",
    )

    app.bot_data['wake_rain_outbox'] = wakeups.after_commit
    app.job_queue.run_repeating(wakeups.poll, interval=30, first=0, name='model-fallback')
    app.add_handler(CommandHandler("start", start))
    app.add_handler(
        CommandHandler(
            "actual",
            bounded_weather_reply(partial(handle_actual, folder_path=folder_path)),
        )
    )
    app.add_handler(MessageHandler(
        filters.TEXT & ~filters.COMMAND,
        bounded_weather_reply(partial(handle_msg, model=model, folder_path=folder_path, norm_stats=norm_stats)),
    ))
    app.add_handler(
        MessageHandler(
            filters.LOCATION,
            partial(
                handle_location,
                model=model,
                folder_path=folder_path,
                norm_stats=norm_stats,
            ),
        )
    )

    app.add_error_handler(on_bot_error)
    app.run_polling()




