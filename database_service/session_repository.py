import asyncio
import time
from typing import List, Optional

import database_service.database as database


class SessionRepository:
    """
    Per-user persistence.

    users.<session>   small record: JD, criteria, batch id
    resumes           ONE DOCUMENT PER RESUME ({user_id, cv_id, ...}) so a user
                      with thousands of resumes never hits MongoDB's 16 MB
                      document limit and a single result can be saved cheaply.
    """

    @staticmethod
    async def save_meta(email: str, meta: dict) -> None:

        await database.users_collection.update_one(
            {"email": email},
            {"$set": {"session": meta}},
        )

    @staticmethod
    async def load_meta(email: str) -> Optional[dict]:

        user = await database.users_collection.find_one(
            {"email": email},
            {"session": 1},
        )

        if user is None or "session" not in user:
            return None

        return user["session"]

    @staticmethod
    async def upsert_resumes(user_id: str, resumes: List[dict]) -> None:
        """Save resumes (each: cv_id, cv_name, scores, total_score, cv_text), 50 at a time."""

        base = time.time()          # each resume gets its own, increasing timestamp -> stable order

        for i in range(0, len(resumes), 50):

            await asyncio.gather(*[
                database.resumes_collection.update_one(
                    {"_id": f"{user_id}:{r['cv_id']}"},
                    {
                        "$set": {
                            "user_id": user_id,
                            "cv_id": r["cv_id"],
                            "cv_name": r["cv_name"],
                            "scores": r["scores"],
                            "total_score": r["total_score"],
                            "cv_text": r["cv_text"],
                            "edu_note": r.get("edu_note", ""),
                        },
                        "$setOnInsert": {"created_at": base + (i + k) * 1e-6},
                    },
                    upsert=True,
                )
                for k, r in enumerate(resumes[i:i + 50])
            ])

    @staticmethod
    async def load_resumes(user_id: str) -> List[dict]:

        cursor = database.resumes_collection.find({"user_id": user_id}).sort("created_at", 1)

        return [doc async for doc in cursor]

    @staticmethod
    async def delete_resumes(user_id: str) -> None:

        await database.resumes_collection.delete_many({"user_id": user_id})

    @staticmethod
    async def clear_legacy_results(email: str) -> None:

        await database.users_collection.update_one(
            {"email": email},
            {"$set": {"session.results": [], "session.processed_files": []}},
        )
