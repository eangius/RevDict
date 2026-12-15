# revdict

Offline multilingual reverse dictionary: describe a concept, get the word. It also defines words, finds similar
words or translations and suggests spellings, in English, Spanish and French.

```python
import revdict

rd = revdict.Engine("en")
print([match.term for match in rd.reverse("the smell of earth after rain", limit=3).matches])
```

```text
['petrichor', 'dew', 'Scotch mist']
```

revdict compares the meaning of your description with every definition in Wiktionary, using an embedding
model that runs locally on the CPU. No network or API key is needed once the data is installed.

```{toctree}
:maxdepth: 2

usage
installation
api
```

## License

The code is MIT licensed. Language packs are derived from [Wiktionary](https://www.wiktionary.org/) (via
[kaikki.org](https://kaikki.org/)) and word frequencies from [wordfreq](https://github.com/rspeer/wordfreq);
they are licensed CC BY-SA 4.0, and that attribution must travel with them.
