# Используем минималистичный образ Python
FROM python:3.9-slim

# Устанавливаем рабочую директорию
WORKDIR /app

# Устанавливаем системные зависимости (нужны для некоторых библиотек поиска и работы с PDF)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Копируем файл с зависимостями
COPY requirements.txt .

# Устанавливаем библиотеки (используем кэширование слоев Docker)
RUN pip install --no-cache-dir -r requirements.txt

# Копируем все файлы проекта:
# - bank_bot.py (сам бот)
# - .env (переменные окружения)
# - папку с PDF-документами 
COPY . .

# Команда для запуска бота
# Используем флаг -u, чтобы логи в консоль выводились мгновенно (unbuffered)
CMD ["python", "-u", "bank_bot.py"]