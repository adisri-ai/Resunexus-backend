import logging

from motor.motor_asyncio import AsyncIOMotorClient

from settings.config import (
    MONGO_URI,
    DATABASE_NAME,
    USERS_COLLECTION,
    RESUMES_COLLECTION,
    JOBS_COLLECTION,
)

client = None
database = None
users_collection = None
resumes_collection = None
jobs_collection = None


async def connect_database():
    global client
    global database
    global users_collection
    global resumes_collection
    global jobs_collection

    client = AsyncIOMotorClient(MONGO_URI)

    database = client[DATABASE_NAME]

    users_collection = database[USERS_COLLECTION]
    resumes_collection = database[RESUMES_COLLECTION]
    jobs_collection = database[JOBS_COLLECTION]

    await ensure_indexes()

    print("MongoDB Connected")


async def ensure_indexes():
    """Indexes the queue and the per-user data need (safe to run on every start)."""

    try:
        # one document per resume, per user
        await resumes_collection.create_index([("user_id", 1), ("created_at", 1)])

        # claim the next job: lowest slot first, then oldest
        await jobs_collection.create_index([("status", 1), ("slot", 1), ("created_at", 1)])
        await jobs_collection.create_index([("user_id", 1), ("batch_id", 1), ("status", 1)])

        # finished / dead jobs delete themselves (keeps the free 512 MB tier small)
        await jobs_collection.create_index("expires_at", expireAfterSeconds=0)

    except Exception:
        logging.exception("Could not create indexes (continuing)")


async def close_database():
    global client

    if client:
        client.close()
