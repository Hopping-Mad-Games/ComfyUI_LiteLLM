# Offline validation

Use a fresh Python 3.12 virtual environment in the project root.

```sh
python -m pip install -r requirements-test.txt
python run_tests.py
```

The runner loads real NumPy before the lightweight dependency stubs, blocks outbound socket connections and invokes pytest. It covers registration and message handling, cache persistence, agent execution, workspace safety and embedding shape checks alongside structural tests. Files that contact services, require model downloads or perform work at import are excluded from discovery. Review those standalone scripts before any separate integration run. The offline suite does not require credentials.
