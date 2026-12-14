# RevDict

Offline multilingual reverse dictionary lookup. Describe a concept, get the best word.
Read the [api-docs](https://eangius.github.io/RevDict/).

## Getting Started

1. Install from public source
    ```bash
    pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
    ```

2. Look up words by description
    ```python
    import revdict

    dictionary = revdict.Engine(input_lang="en")
    for lookup in dictionary.reverse(query="a vast body of salt water").matches:
        print(f"{lookup.score:.3f} @ [{lookup.term}]: {lookup.sense.definition}")
    ```
