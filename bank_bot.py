import os
import asyncio
import logging
from aiogram import Bot, Dispatcher, Router, types
from aiogram.filters import Command
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.globals import set_llm_cache
from langchain_community.cache import InMemoryCache

# Загрузка окружения
load_dotenv()
API_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN") # Добавь токен бота в .env
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")

# Инициализация компонентов RAG
def get_embeddings():
    model_name = "intfloat/multilingual-e5-large"
    model_kwargs = {'device': 'cpu'} 
    encode_kwargs = {'normalize_embeddings': True} # E5 требует нормализации

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

    return embeddings

embeddings = get_embeddings()
llm = ChatOpenAI(
    model_name=os.getenv("MODEL_NAME"), 
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
    openai_api_base="https://openrouter.ai/api/v1"
)

# Включаем кеш в памяти
set_llm_cache(InMemoryCache())

# Функция инициализации БД
def get_documents():
    pdf_folder = "./data/"
    documents = []

    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(pdf_folder, file))
            # Загружаем и сразу очищаем от лишних пробелов/переносов
            raw_docs = loader.load()
            for doc in raw_docs:
                doc.page_content = " ".join(doc.page_content.split())
            documents.extend(raw_docs)

    return documents

def get_vector_db():
    if os.path.exists(CHROMA_PATH):
        print("--- Загрузка существующей базы знаний ---")
        return Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    else:
        print("--- Создание новой базы знаний ---")
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=30,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = recursive_splitter.split_documents(get_documents())
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PATH
        )
        return vector_db

vector_db = get_vector_db()

vector_retriever = vector_db.as_retriever(
    search_type="mmr", 
    search_kwargs={'k': 3, 'fetch_k': 10}
)

# Настройка RAG-цепочки
# Системный промпт
system_prompt = """Вы — высококвалифицированный помощник банковского консультанта Т-Банка.
                    Ваша задача: отвечать на вопросы клиентов, используя ТОЛЬКО предоставленный контекст.

                    Правила работы:
                    1. Если в контексте нет ответа, честно скажите: "К сожалению, у меня нет информации по данному вопросу в базе знаний."
                    2. Если вопрос касается цифр (ставки, лимиты, сроки), приводите их точно как в документе.
                    3. Соблюдайте вежливый, деловой тон.
                    4. В конце ответа ОБЯЗАТЕЛЬНО указывайте источник (название файла).
                    5. Не выдумывайте условия, которых нет в тексте.

                    Контекст:
                    {context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

contextualize_q_system_prompt = "Используя историю чата и последний вопрос пользователя, сформулируйте отдельный вопрос, который можно понять без истории чата."
context_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, vector_retriever, context_q_prompt
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

qa_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

# Хранилище истории диалогов (в памяти)
# Формат: {user_id: [list_of_messages]}
user_histories = {}

# Инициализация бота
bot = Bot(token=API_TOKEN)
router = Router()

@router.message(Command("start"))
async def cmd_start(message: types.Message):
    user_histories[message.from_user.id] = []
    await message.answer("Здравствуйте! Я ваш финансовый консультант. Какой у вас вопрос по тарифам?")

@router.message()
async def handle_message(message: types.Message):
    user_id = message.from_user.id
    
    # Инициализируем историю, если пользователя нет в словаре
    if user_id not in user_histories:
        user_histories[user_id] = []
    
    # Визуальная индикация того, что бот "думает"
    await bot.send_chat_action(message.chat.id, "typing")

    # Получаем релевантные документы из ретривера напрямую
    # Это нужно, чтобы проверить, нашел ли поиск хоть что-то
    docs = await history_aware_retriever.ainvoke({
        "input": message.text, 
        "chat_history": user_histories.get(user_id, [])
    })

    # Если документов нет совсем (пустой список)
    if not docs:
        await message.answer("Извините, я не нашел информации по вашему запросу в документах банка.")
        return
    
    try:
        # Асинхронный вызов RAG
        response = await rag_chain.ainvoke({
            "input": message.text,
            "chat_history": user_histories[user_id]
        })
        
        answer = response["answer"]
        
        # Обновляем историю (храним последние 6 сообщений для экономии)
        user_histories[user_id].extend([
            ("human", message.text),
            ("ai", answer)
        ])
        user_histories[user_id] = user_histories[user_id][-6:]
        
        await message.answer(answer)
        
    except Exception as e:
        logging.error(f"Error: {e}")
        await message.answer("Произошла ошибка при обработке запроса. Пожалуйста, попробуйте позже.")

async def main():
    dp = Dispatcher()
    dp.include_router(router)
    print("Бот запущен...")
    # Запускаем поллинг
    await dp.start_polling(bot)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Бот выключен")