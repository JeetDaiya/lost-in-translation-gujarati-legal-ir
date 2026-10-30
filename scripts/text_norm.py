"""Text clean-up shared by the retrieval scripts."""
import re

# Forum text often has no space after a full stop ("years.my"). Add the space, but leave
# abbreviations (b.tech, i.e., Rs.500) and domains (.com) alone.
# MUST stay identical to GLUED / fix_spacing in scripts/translate.py.
GLUED = re.compile(r"([A-Za-z0-9]{2})([.?!,])(?!(?:com|in|org|net|co)\b)([A-Za-z])")


def fix_spacing(text):
    return GLUED.sub(r"\1\2 \3", text)
