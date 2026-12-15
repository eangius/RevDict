# revdict

**Find the word on the tip of your tongue.** Describe what you mean, and revdict returns the words that fit:

```python
import revdict

rd = revdict.Engine("en")
[match.term for match in rd.reverse("the smell of earth after rain", limit=3).matches]
```

```text
['petrichor', 'dew', 'Scotch mist']
```

The same engine is also a dictionary, thesaurus, translator and spell checker:

| You have | Call | You get |
|---|---|---|
| a description | `rd.reverse("a person who loves books")` | words that fit it |
| a word | `rd.define("ocean")` | its definitions and pronunciation |
| a word | `rd.similar("happy")` | words close in meaning, per sense |
| a word | `rd.translate("library", output_lang="es")` | its translations |
| a misspelling | `rd.spell("acommodate")` | likely spellings |
| any of these | `rd("…")` | whichever lookup fits |

## Why revdict

- **Meaning, not keywords.** Your description is compared by meaning with every Wiktionary definition (about
  330,000 English words and phrases), so it needn't share a single word with the answer.
- **Offline and private.** An embedding model runs locally on the CPU: no API key, no GPU, and no network once
  the data is installed.
- **Multilingual.** English, Spanish and French; describe in one language, get words in another.
- **Light and fast.** Three dependencies (numpy, onnxruntime, tokenizers); tens of milliseconds per lookup.

```{toctree}
:maxdepth: 2

installation
usage
api
```

## License

The code is MIT licensed. Language packs are derived from [Wiktionary](https://www.wiktionary.org/) (via
[kaikki.org](https://kaikki.org/)) and word frequencies from [wordfreq](https://github.com/rspeer/wordfreq);
they are licensed CC BY-SA 4.0, and that attribution must travel with them.
