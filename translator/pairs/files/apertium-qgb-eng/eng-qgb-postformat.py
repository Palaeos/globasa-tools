"""After generation: mid-sentence "Mi" (from English "I", always capitalised) is lowered; sentence case is qgb-case.py capitalise, the last step of the mode (it also capitalises a sentence whose first word the transfer dropped or moved:
"The cat saw" -> Myaw le oko). Reads and writes the stream after the post-generator.

An English article the transfer could not attach to a noun phrase reaches the output untranslated
(@the, @a): Globasa has no articles, so it is dropped (Ajabu, @the lao manixu -> lao manixu)."""
import re
import sys



# English "I" is always capitalised, so its Globasa pronoun comes out as "Mi" mid-sentence.
MI = re.compile(r"\bMi\b")


# an untranslated article (the generator escapes the @), with the blank after it
ARTICLE = re.compile(r"\\?@(?:[Tt]he|[Aa]n?)\b[ \t]*(?=\S)")


def main():
    text = ARTICLE.sub("", MI.sub("mi", sys.stdin.read()))
    sys.stdout.write(text)
    sys.stdout.flush()


main()
