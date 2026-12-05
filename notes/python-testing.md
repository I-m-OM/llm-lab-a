# Python testing

- Use `monkeypatch` to change environment variables inside one test.
- Use `tmp_path` so tests never touch real files.
- Mock the network; a unit test should be fast, free and repeatable.
