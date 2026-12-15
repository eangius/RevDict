# Usage

The examples below are real runs on the full English pack; results differ slightly on a sample pack or another
version. To run them yourself, see [Installation](installation.md).

## Your first lookup

Create an {class}`~revdict.Engine` for a language, then describe what you're looking for:

```python
import revdict

rd = revdict.Engine("en")
for match in rd.reverse("the smell of earth after rain", limit=5).matches:
    print(f"{match.score:.3f}  {match.term}")
```

```text
0.629  petrichor
0.605  dew
0.599  Scotch mist
0.582  humidity
0.565  floral
```

The first call loads the pack and the embedding model, which takes about a second. The engine keeps them
loaded, so later calls take tens of milliseconds.

## Reading results

{meth}`~revdict.Engine.reverse` returns a {class}`~revdict.Result`. Its `matches` are
{class}`~revdict.Match` objects, best first. Each word is scored by the one meaning, a
{class}`~revdict.Sense`, that fits your description best:

```python
for match in rd.reverse("a vast body of salt water", limit=3).matches:
    sense = match.sense
    print(f"{match.score:.3f}  {match.term} ({sense.pos}): {sense.definition}")
```

```text
0.635  salt water (noun): Any water containing a significant amount of dissolved salt or salts.
0.633  saline (noun): A salt spring; a place where salt water is collected in the earth.
0.631  salt lake (noun): A landlocked body of water with a high concentration of salts and other dissolved minerals.
```

`sense.tags` holds the dictionary's usage labels, such as `("archaic",)` or `("informal", "slang")`.

A score is a similarity: higher is better. Compare scores within one call, not across languages or settings.

## One call for everything

Calling the engine picks the lookup from the text itself, and the result's `mode` says which one ran:

```python
for text in ["the smell of earth after rain", "petrichor", "petrikor"]:
    print(f"{text!r:34} {rd(text).mode}")
```

```text
'the smell of earth after rain'    reverse
'petrichor'                        define
'petrikor'                         spell
```

A known word or phrase gives its definitions and similar words, a single unknown word gives spelling
suggestions, and anything else is a reverse lookup. To force one, call {meth}`~revdict.Engine.reverse`,
{meth}`~revdict.Engine.define`, {meth}`~revdict.Engine.similar` or {meth}`~revdict.Engine.spell`: for example,
`rd.reverse("cold")` treats "cold" as a description. Only reverse lookups load the embedding model.

## Definitions

{meth}`~revdict.Engine.define` returns an {class}`~revdict.Entry`, with senses in dictionary order:

```python
entry = rd.define("ocean")
print(entry.term, entry.ipa)
for sense in entry.senses[:3]:
    print(f"({sense.pos}) {sense.definition}")
```

```text
ocean /ˈəʊ.ʃən/
(noun) One of the large bodies of water separating the continents.
(noun) The continuous body of salt water covering a majority of the Earth's surface.
(noun) Water belonging to an ocean.
```

Inflected and variant spellings lead to their base word ("leaves" → "leave"). When a spelling also has an entry of
its own, you get that entry, and `form_of` names the base words: `rd.define("dogs").form_of` is `("dog",)`.
An exact-case match is preferred, then any case.

The engine also works as a read-only mapping of its language's words:

```python
"ocean" in rd  # True
rd["ocean"]  # the same Entry as rd.define("ocean")
len(rd)  # 328317 terms
list(rd)[:3]  # every term, alphabetically: ['$100 hamburger', '$2 shop', '$DEITY']
```

An unknown word raises {class}`~revdict.TermNotFoundError`, which is also a `KeyError`; its `suggestions` hold
close spellings:

```text
'oecan' is not in the 'en' dictionary; did you mean ocean, pecan, decan, Oscan, can?
```

## Similar words

{meth}`~revdict.Engine.similar` finds the words whose definitions are closest to each sense of a word, one
{class}`~revdict.SimilarGroup` per sense:

```python
for group in rd.similar("happy", limit=5)[:2]:
    print(group.sense.definition)
    print("   ", [match.term for match in group.matches])
```

```text
Having a feeling arising from a consciousness of well-being or of enjoyment; enjoying good of any kind, such as comfort, peace, or tranquillity; blissful, contented, joyous.
    ['pleasure', 'enjoyment', 'utility', 'satisfaction', 'warm']
Experiencing the effect of favourable fortune; favored by fortune or luck; fortunate, lucky.
    ['fortuitous', 'lucky', 'luck in', 'right', 'luckily']
```

The words are related in meaning, not guaranteed synonyms. Each sense takes about 6 ms, so a word with many
senses ("run" has 117) takes most of a second; `sense=0` asks for one sense only.

## Other languages and translations

An engine looks words up in its `input_lang` and returns words in the same language, unless `output_lang` says
otherwise; both can also be given per call. Packs exist for English (`en`), Spanish (`es`) and French (`fr`). Their
definitions are always in English: a Spanish or French word has its Wiktionary translation glosses plus the full
English definitions of the senses it translates. Descriptions can be written in any language the model reads:

```python
es = revdict.Engine("es")
[m.term for m in es.reverse("persona que ama los libros", limit=5).matches]
```

```text
['lector', 'bibliófilo', 'abonado', 'suscriptor', 'aficionado']
```

With an `output_lang` different from the input language, similar words become candidate translations.
{meth}`~revdict.Engine.translate` is the same method as `similar`, under that name:

```python
[m.term for m in rd.translate("library", output_lang="es", limit=5)[0].matches]
```

```text
['biblioteca', 'escuela', 'colegio', 'ateneo', 'grupo escolar']
```

Each language a call touches downloads its own pack on first use.

## Spelling

{meth}`~revdict.Engine.spell` suggests known words a few edits away, ignoring case: fewest edits first, then the
most common words:

```python
for suggestion in rd.spell("acommodate", limit=3):
    print(suggestion.distance, suggestion.term)
```

```text
1 accommodate
2 accommodated
2 accommodates
```

A swap of two adjacent letters counts as one edit ("teh" → "the"). Words the dictionary lists only as
misspellings are not known words, so `rd("recieve")` suggests "receive". Obsolete spellings are real words,
though: "seperate" defines "separate". A correctly spelt word used wrongly ("their" for "there") is not caught.

## Tuning results

Every setting can be given to the engine, as a default for all calls, or to a single call. They apply to reverse
lookups and similar words:

```python
rd = revdict.Engine("en", limit=10)  # default for every call
rd.reverse("a person who loves books", limit=3)  # this call only
```

| Setting | Default | Effect |
|---|---|---|
| `limit` | `20` | Maximum number of matches returned (per sense, for similar words). |
| `min_score` | `None` | Drop matches scoring below this value. |
| `rarity` | `-0.25` | Word-frequency preference, from `-1` (favour common words) through `0` (off) to `1` (favour rare words). |
| `dims` | `512` | Vector length compared: `32`, `64`, `128`, `256` or `512`. Shorter is faster and coarser. |

`rarity` changes which kind of word comes first:

```python
for rarity in (-1, 0.5):
    print(rarity, [m.term for m in rd.reverse("a person who loves books", limit=4, rarity=rarity).matches])
```

```text
-1 ['word lover', 'book-reader', 'man', 'book lover']
0.5 ['philologist', 'bibliophile', 'word lover', 'book-reader']
```

`min_score` returns however many words clear a bar, instead of a fixed number:

```python
[m.term for m in rd.reverse("a vast body of salt water", min_score=0.6).matches]
```

```text
['salt water', 'saline', 'salt lake', 'body of water', 'seawater', 'sea', 'salt flat']
```

## Memory

The engine keeps its pack and model loaded until it's discarded; {meth}`~revdict.Engine.close`, or a `with`
block, releases them sooner. `low_memory=False` trades about 0.4 GB more memory for ~20% faster queries, with
identical results. An engine is not thread-safe: give each thread its own.

## Handling errors

Every error revdict raises on purpose derives from {class}`revdict.Error`: {class}`~revdict.DownloadError`,
{class}`~revdict.NotInstalledError` (only with `offline=True`), {class}`~revdict.PackError` and
{class}`~revdict.TermNotFoundError`. Invalid arguments, such as a blank query or `dims=100`, raise `ValueError`.

```python
try:
    revdict.Engine("fr", offline=True).reverse("le chat")
except revdict.NotInstalledError as error:
    print(error)
```

```text
language pack 'fr' is not installed at ~/Library/Application Support/revdict/packs/fr
```

## Not available yet

The query syntax (`${…}`, `-{…}`, `&{…}`) is planned; text using it currently raises `NotImplementedError`.
