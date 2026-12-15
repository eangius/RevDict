# Usage

Examples are real runs on the English, Spanish and French packs; every parameter is in the
{doc}`API reference <api>`.

## Reverse lookup

Describe a concept to {meth}`~revdict.Engine.reverse`. Each {class}`~revdict.Match` holds a word, its score
(higher is better; compare within one call only) and the {class}`~revdict.Sense` that fits best:

```python
import revdict

rd = revdict.Engine("en")
for match in rd.reverse("a vast body of salt water", limit=3).matches:
    print(f"{match.score:.3f}  {match.term} ({match.sense.pos}): {match.sense.definition}")
```

```text
0.698  salt lake (noun): A landlocked body of water with a high concentration of salts and other dissolved minerals.
0.684  salt water (noun): Any water containing a significant amount of dissolved salt or salts.
0.679  saline (noun): A salt spring; a place where salt water is collected in the earth.
```

The first call loads the language pack and the embedding model (about a second); later calls take tens of
milliseconds.

Words rank by closeness in meaning first. Definitions that share words with the description get a small bonus, and
when an English description tells the kind of word ("to …" → a verb, "a …" → a noun), other kinds lose a little.

## One call for everything

Calling the engine picks the lookup that fits the text, and the result's `mode` says which one ran: a known word
is defined, a single unknown word is spell-checked, anything else is a reverse lookup.

```python
for text in ["the smell of earth after rain", "petrichor", "petrikor"]:
    print(f"{text!r:34} {rd(text).mode}")
```

```text
'the smell of earth after rain'    reverse
'petrichor'                        define
'petrikor'                         spell
```

## Definitions

{meth}`~revdict.Engine.define` returns an {class}`~revdict.Entry`, senses in dictionary order. Inflections lead
to their base word ("leaves" → "leave"):

```python
entry = rd.define("ocean")
print(entry.term, entry.ipa)
for sense in entry.senses[:2]:
    print(f"({sense.pos}) {sense.definition}")
```

```text
ocean /ˈəʊ.ʃən/
(noun) One of the large bodies of water separating the continents.
(noun) The continuous body of salt water covering a majority of the Earth's surface.
```

The engine is also a read-only mapping of its words: `"ocean" in rd`, `rd["ocean"]`, `len(rd)`, `list(rd)`.
An unknown word raises {class}`~revdict.TermNotFoundError` (a `KeyError`) with spelling suggestions:

```text
'oecan' is not in the 'en' dictionary; did you mean ocean, pecan, decan, Oscan, can?
```

## Similar words

{meth}`~revdict.Engine.similar` gives the words closest in meaning to each sense of a word, one
{class}`~revdict.SimilarGroup` per sense (`sense=0` asks for the first only). They are related, not
guaranteed synonyms:

```python
for group in rd.similar("happy", limit=5)[:2]:
    print([match.term for match in group.matches])
```

```text
['pleasure', 'enjoyment', 'utility', 'satisfaction', 'warm']
['fortuitous', 'lucky', 'luck in', 'right', 'luckily']
```

## Other languages

Packs exist for English (`en`), Spanish (`es`) and French (`fr`). An engine reads words in its `input_lang` and
returns words in its `output_lang` (by default the same); either can also be set per call. Descriptions can be
written in any language:

```python
es = revdict.Engine("es")
[match.term for match in es.reverse("persona que ama los libros", limit=5).matches]
```

```text
['lector', 'bibliófilo', 'abonado', 'suscriptor', 'aficionado']
```

With another output language, similar words become candidate translations; {meth}`~revdict.Engine.translate`
is `similar` under that name:

```python
[match.term for match in rd.translate("library", output_lang="fr", limit=5)[0].matches]
```

```text
['bibliothèque', 'librairie', 'école', 'collège', "maison d'édition"]
```

Like similar words, they are related in meaning, not guaranteed equivalents ("librairie" is a bookshop).
Definitions are in English for every language, and each language downloads its own pack on first use.

## Spelling

{meth}`~revdict.Engine.spell` suggests known words a few edits away, fewest edits first, then the most common:

```python
[(suggestion.term, suggestion.distance) for suggestion in rd.spell("acommodate", limit=3)]
```

```text
[('accommodate', 1), ('accommodated', 2), ('accommodates', 2)]
```

It catches misspelt words, not real words used wrongly ("their" for "there").

## Tuning results

Settings given to the {class}`~revdict.Engine` are defaults that each call can override. `rarity` favours common
(`-1`) or rare (`1`) words:

```python
for rarity in (-1, 0.5):
    print(rarity, [m.term for m in rd.reverse("a person who loves books", limit=4, rarity=rarity).matches])
```

```text
-1 ['book-reader', 'book lover', 'word lover', 'bibliophile']
0.5 ['bibliophile', 'book-reader', 'book lover', 'philologist']
```

`min_score` returns however many words clear a bar, instead of a fixed `limit`:

```python
[match.term for match in rd.reverse("a vast body of salt water", min_score=0.65).matches]
```

```text
['salt lake', 'salt water', 'saline', 'sea', 'World Ocean', 'mere', 'ocean', 'body of water']
```

## Errors and resources

Every error revdict raises on purpose derives from {class}`revdict.Error`; invalid arguments raise `ValueError`.

```python
try:
    revdict.Engine("fr", offline=True, data_dir="/tmp/empty").reverse("le chat")
except revdict.NotInstalledError as error:
    print(error)
```

```text
language pack 'fr' is not installed at /tmp/empty/packs/fr
```

An engine keeps its packs and model loaded until {meth}`~revdict.Engine.close` or the end of a `with` block.
It is not thread-safe: give each thread its own.
