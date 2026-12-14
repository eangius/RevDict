# RevDict

Offline multilingual reverse dictionary lookup. Describe a concept, get the best word.

## Getting Started

1. Install from public source
    ```bash
    pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
    ```

2. Look up words by description
    ```python
    import revdict

    dictionary = revdict.Engine("en")
    for match in dictionary.reverse("a vast body of salt water").matches:
        print(f"{match.score:.3f} @ [{match.term}]: {match.sense.definition}")
    ```
