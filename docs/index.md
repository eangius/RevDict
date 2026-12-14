# revdict

Offline multilingual reverse dictionary: describe a concept, get the word.

```python
import revdict

rd = revdict.Engine("en")
for match in rd.reverse("a vast body of salt water").matches:
    print(f"{match.score:.3f} {match.term}: {match.sense.definition}")
```

```{toctree}
:maxdepth: 2

api
```
