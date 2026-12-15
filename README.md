# Reverse Dictionary

[![ci](https://github.com/eangius/RevDict/actions/workflows/ci.yml/badge.svg)](https://github.com/eangius/RevDict/actions/workflows/ci.yml)

Find the word on the tip of your tongue: an offline, multilingual reverse dictionary that is also a
dictionary, thesaurus, translator and spell checker. Read the [documentation](https://eangius.github.io/RevDict/).

```bash
pip install "git+https://github.com/eangius/RevDict#subdirectory=library"
```

```python
import revdict

rd = revdict.Engine("en")
[match.term for match in rd.reverse("the smell of earth after rain", limit=3).matches]
# ['petrichor', 'Scotch mist', 'dew']
```
