# Setup Notes

Record any setup issues (and their resolutions) here as you encounter them.
This file is for your own troubleshooting record and for the SI/TA team to
reference if they need to help debug.

## Issue 1
# Setup Notes

## Windows UTF-8 Encoding Issue During Test Execution

While running the test suite on Windows, one test failed with a `UnicodeDecodeError` when reading `data/corpus.jsonl`:

```text
UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d
```

The corpus file itself was valid UTF-8 and could be read successfully using:

```python
open("data/corpus.jsonl", encoding="utf-8")
```

The issue occurred because the test opened the file without explicitly specifying an encoding. On Windows, Python may default to the system code page (`cp1252`), which cannot decode certain UTF-8 characters contained in the corpus.

To verify the file integrity, I confirmed that the corpus could be loaded correctly with UTF-8 encoding. The retrieval implementation, schema creation, ingestion pipeline, and evaluation functions all executed successfully. The failure was related to platform-specific text encoding behavior rather than the retrieval code itself.

This issue can be avoided by running Python with UTF-8 mode enabled (`PYTHONUTF8=1`) or by explicitly opening files with `encoding="utf-8"` when reading UTF-8 datasets.
