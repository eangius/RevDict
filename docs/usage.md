# Usage

All examples use the full English pack; see [Installation](installation.md). Scores and rankings come from
real runs and will differ slightly on a sample pack or another version.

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

## Tuning results

Every setting can be given to the engine, as a default for all calls, or to a single call:

```python
rd = revdict.Engine("en", limit=10)          # default for every call
rd.reverse("a person who loves books", limit=3)  # this call only
```

| Setting | Default | Effect |
|---|---|---|
| `limit` | `20` | Maximum number of matches returned. |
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

## Freeing memory

The engine holds the pack and model (about 1.4 GB for English) until it's discarded. To release them sooner,
call {meth}`~revdict.Engine.close`, or use the engine as a context manager:

```python
with revdict.Engine("en") as rd:
    print(rd.reverse("a word that reads the same backwards", limit=1).matches[0].term)  # palindrome
```

A closed engine reloads its data if used again. An engine is not thread-safe: give each thread its own.

## Handling errors

Every error revdict raises on purpose derives from {class}`revdict.Error`:

| Error | Raised when |
|---|---|
| {class}`~revdict.NotInstalledError` | The language pack or the model isn't in the data folder. `.lang` is the missing language (`None` for the model) and `.path` where it was expected. |
| {class}`~revdict.PackError` | A pack is corrupt, incomplete, or was built for a different model. |

Invalid arguments, such as a blank query or `dims=100`, raise `ValueError`.

```python
try:
    revdict.Engine("fr").reverse("le chat")
except revdict.NotInstalledError as error:
    print(error)
```

```text
language pack 'fr' is not installed at ~/Library/Application Support/revdict/packs/fr
```

## Not available yet

Looking up a word's definitions, finding similar words or translations, spelling suggestions and the query
syntax (`${…}`, `-{…}`, `&{…}`) are planned. Queries using that syntax currently raise
`NotImplementedError`.
