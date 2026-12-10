from qgent.users import hash_password, verify_password


def test_password_round_trip():
    stored = hash_password("correct horse battery staple")
    assert stored.startswith("pbkdf2_sha256$")
    assert verify_password("correct horse battery staple", stored) is True
    assert verify_password("wrong", stored) is False


def test_malformed_hash_is_rejected():
    assert verify_password("x", "!bootstrap") is False
    assert verify_password("x", "") is False
    assert verify_password("x", "not-a-hash") is False


def test_salt_makes_hashes_unique():
    first = hash_password("same")
    second = hash_password("same")
    assert first != second
    assert verify_password("same", first)
    assert verify_password("same", second)
