# Інтеграції: Google Sheets і Telegram

Локальна таблиця `var/documents.xlsx` працює без акаунтів. Google Sheets і Telegram вмикаються, щойно в `.env` з'являються їхні змінні. Обидві інтеграції перевірено лише на імітаціях, без справжніх акаунтів.

| Змінна | Призначення |
|---|---|
| `GOOGLE_SHEET_ID` | ID таблиці з її адреси |
| `GOOGLE_CREDENTIALS_FILE` | шлях до JSON-ключа сервісного акаунта, типово `secrets/google.json` |
| `TELEGRAM_BOT_TOKEN` | токен бота |
| `TELEGRAM_CHAT_ID` | ID чату для сповіщень |

Файл `.env` і теку `secrets/` не можна комітити чи показувати на відео.

## Google Sheets

1. Відкрийте [Google Cloud Console](https://console.cloud.google.com/) і створіть проєкт.
2. У розділі **APIs & Services → Library** увімкніть **Google Sheets API**.
3. У **IAM & Admin → Service Accounts** натисніть **Create service account** і задайте ім'я, наприклад `docflow`. Ролі проєкту не потрібні.
4. В акаунті відкрийте **Keys → Add key → Create new key → JSON** і збережіть файл як `secrets/google.json`.
5. Створіть порожню таблицю в Google Sheets, натисніть **Share** і додайте e-mail сервісного акаунта (поле `client_email` у JSON) з правом **Editor**.
6. Скопіюйте ID з адреси `https://docs.google.com/spreadsheets/d/<ID>/edit` у `GOOGLE_SHEET_ID`.

Аркуші «Документи» і «Позиції» створюються самі. На обох є колонка «Статус»: туди потрапляють і документи, які ще чекають на людину, тому в підсумках рахуйте лише рядки зі статусом «Прийнято». Якщо таблиця створена раніше і на аркуші «Позиції» цієї колонки немає, вона додасться сама.

Не змінюйте заголовки й порядок колонок: запис зупиниться з помилкою. Для власних розрахунків заведіть окремий аркуш.

Помилка 403 або «not found» зазвичай означає, що таблицю не відкрито для `client_email` або API не ввімкнено. Після виправлення запустіть `docflow redeliver`.

Якщо таблицю підключено пізніше або ви завели нову, `docflow redeliver --all --sink gsheets` перенесе туди всі вже оброблені документи.

## Telegram

1. Напишіть [@BotFather](https://t.me/BotFather) команду `/newbot`. Отриманий токен запишіть у `TELEGRAM_BOT_TOKEN`.
2. Надішліть своєму боту будь-яке повідомлення: бот не може почати розмову першим.
3. Дізнайтеся ID чату:

   ```bash
   set -a; source .env; set +a
   curl -s "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/getUpdates"
   ```

   Значення `result[].message.chat.id` запишіть у `TELEGRAM_CHAT_ID`. Для груп воно від'ємне.

Якщо токен потрапив до чужих рук, випустіть новий командою `/revoke` у BotFather.

## Повторна доставка

- Excel і Google Sheets оновлюють рядок за ID (sha256 файлу), тому копій не буде. Після `docflow review approve`, `reject` або `reopen` статус у таблицях теж оновлюється.
- Telegram не має ключа ідемпотентності. Якщо процес впаде між надсиланням і позначкою про доставку, повідомлення прийде вдруге.
- Помилки мережі, 408, 429 і 5xx повторюються автоматично. Решта чекає на виправлення налаштувань і `docflow redeliver`.
- `docflow redeliver --all` заново заповнює лише таблиці. Сповіщення в Telegram повторно не надсилаються, якщо не вказати `--sink telegram`.
