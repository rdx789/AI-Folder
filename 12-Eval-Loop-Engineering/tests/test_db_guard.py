"""create_access_request must not file a duplicate (server/db.py, ported from Lesson 11).

Runs against the in-memory seed DB, no server needed. Same-name employees (two Mayas,
two Rachels) are separate people: the guard keys on employee_id.
"""

import db  # agent/server is put on the path by conftest


def test_the_duplicate_guard_and_lookup():
    db.reset()


    def count():
        return db._conn().execute("SELECT COUNT(*) FROM access_requests").fetchone()[0]


    before = count()

    # Rachel (E010) already has AR001 for Webex at standard_user, status blocked: no new row.
    got = db.create_access_request("E010", "Webex", "need it")
    assert got["request_id"] == "AR001" and got["already_exists"] and got["status"] == "blocked", got
    assert count() == before

    # Maya (E001) has no Webex request (her AR004 is Salesforce): the first call files one...
    first = db.create_access_request("E001", "Webex", "joining Customer Success")
    assert first["request_id"] == "AR005" and "already_exists" not in first, first
    assert count() == before + 1

    # ...and the second call returns it instead of filing AR006.
    again = db.create_access_request("E001", "Webex", "same again")
    assert again["request_id"] == "AR005" and again["already_exists"], again
    assert count() == before + 1

    # A different access level on the same system is a different request, and then it dedupes too.
    admin = db.create_access_request("E010", "Webex", "admin rights", access_level="admin")
    assert admin["request_id"] == "AR006" and "already_exists" not in admin, admin
    admin_again = db.create_access_request("E010", "Webex", "admin rights", access_level="admin")
    assert admin_again["request_id"] == "AR006" and admin_again["already_exists"], admin_again

    # A closed request does not block: AR003 (E009, S010) is approved.
    sysname = db._conn().execute("SELECT system_name FROM systems WHERE system_id='S010'").fetchone()[0]
    new = db.create_access_request("E009", sysname, "second request after the approved one")
    assert new["request_id"] == "AR007" and "already_exists" not in new, new

    # People who share a first name are separate employees: the two Mayas (E001 Cohen, E020
    # Rosen) and the two Rachels (E010 Stein has AR001 for Webex, E009 Green does not).
    maya2 = db.create_access_request("E020", "Webex", "other Maya")
    assert maya2["request_id"] == "AR008" and "already_exists" not in maya2, maya2
    rachel2 = db.create_access_request("E009", "Webex", "other Rachel")
    assert rachel2["request_id"] == "AR009" and "already_exists" not in rachel2, rachel2
    assert {r["request_id"] for r in db.list_employee_access_requests("E020")} == {"AR008"}
    assert "AR001" not in {r["request_id"] for r in db.list_employee_access_requests("E009")}

    # The lookup says which requests are open (the graph's approval gate relies on this).
    rows = {r["request_id"]: r["open"] for r in db.list_employee_access_requests("E010")}
    assert rows == {"AR001": True, "AR006": True}, rows
    assert db.list_employee_access_requests("E009")[-1]["open"] is False  # AR003, approved

    # Existing validation still holds.
    for args in [("E999", "Webex", "x"), ("E010", "NoSuchSystem", "x")]:
        try:
            db.create_access_request(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {args}")

    db.reset()


def test_a_duplicate_says_it_was_not_filed():
    """The model read an `already_exists` record and wrote "has been filed as AR001" (pair12-2,
    S4 t8). The record itself must say nothing new was filed, and which request it is."""
    db.reset()

    dup = db.create_access_request("E010", "Webex", "need it")  # AR001 is open
    assert "NOT FILED" in dup["note"] and "AR001" in dup["note"], dup

    fresh = db.create_access_request("E001", "Webex", "joining Customer Success")
    assert "note" not in fresh, fresh  # a real filing carries no such note
