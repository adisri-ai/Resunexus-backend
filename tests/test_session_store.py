"""
Run from the backend folder:  python tests/test_session_store.py
Per-user persistence + one-time migration of the OLD saved format (results embedded in the user
document) to the new one (one document per resume). Uses mongomock-motor.
"""
import asyncio, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mongomock_motor import AsyncMongoMockClient
import database_service.database as dbm
dbm.AsyncIOMotorClient = AsyncMongoMockClient
from models.app_models import CurrentSession
from session_service.session_manager import SessionManager
import queue_service.jobs as QJ

async def main():
    await dbm.connect_database(); QJ.init_queue()

    # a user saved by the OLD version: everything embedded in users.session
    await dbm.users_collection.insert_one({"email": "old@x.com", "session": {
        "jd_name": "old_jd.pdf", "jd_text": "We need Python", "skills": ["Python", "SQL"],
        "results": [{"cv_name": f"cv{i}.pdf", "scores": [i, 10 - i], "total_score": 5.0, "cv_text": f"resume text {i}"} for i in range(3)],
        "processed_files": ["cv0.pdf"]}})
    await dbm.users_collection.insert_one({"email": "new@x.com", "session": {}})

    sm = SessionManager()
    s = await sm.get("old-id", "old@x.com")
    assert s.jd_name == "old_jd.pdf" and s.skills == ["Python", "SQL"] and len(s.results) == 3
    assert s.status.processed == 3 and not s.status.processing
    docs = [d async for d in dbm.resumes_collection.find({"user_id": "old-id"})]
    assert len(docs) == 3 and {d["cv_name"] for d in docs} == {"cv0.pdf", "cv1.pdf", "cv2.pdf"}
    meta = (await dbm.users_collection.find_one({"email": "old@x.com"}))["session"]
    assert "results" not in meta and meta["jd_name"] == "old_jd.pdf"          # embedded copy removed
    print("OK  old-format user migrated: 3 resumes -> 3 documents, embedded copy dropped")

    # loading again (a restart) gives the same data from the new format
    sm2 = SessionManager(); s2 = await sm2.get("old-id", "old@x.com")
    assert [r.cv_name for r in s2.results] == ["cv0.pdf", "cv1.pdf", "cv2.pdf"] and [r.cv_id for r in s2.results] == [r.cv_id for r in s.results]
    print("OK  reload after migration is identical (same content ids)")

    # users are independent
    other = await sm2.get("new-id", "new@x.com")
    assert other.results == [] and other is not s2 and sm2.peek("old-id") is s2
    other.jd_name = "mine.pdf"; assert s2.jd_name == "old_jd.pdf"
    print("OK  users get separate sessions")

    # concurrent first requests load the session only once
    sm3 = SessionManager()
    a, b, c = await asyncio.gather(sm3.get("old-id", "old@x.com"), sm3.get("old-id", "old@x.com"), sm3.get("old-id", "old@x.com"))
    assert a is b is c
    print("OK  simultaneous first requests share one loaded session")

    # idle eviction keeps busy users
    sm3._sessions["old-id"].last_active = 0
    sm3._sessions["old-id"].status.processing = True
    await sm3.evict_idle(QJ.job_queue); assert sm3.peek("old-id") is not None
    sm3._sessions["old-id"].status.processing = False
    await sm3.evict_idle(QJ.job_queue); assert sm3.peek("old-id") is None
    print("OK  idle sessions are freed, busy ones are kept")

asyncio.run(main())
